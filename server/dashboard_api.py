"""LeanLLM v0.1.0 Dashboard Router & Telemetry Store.

Exposes the exact mount contract defined in docs/swarm/CONTRACTS_GATEWAY.md Section 2:
  - TelemetryStore (Protocol)
  - DashboardDeps (frozen dataclass)
  - create_dashboard_router(deps: DashboardDeps) -> APIRouter
  - DashboardTelemetryStore (concrete default store ported from telemetry_bridge.py
    without starting any standalone server, socket, or bridge subprocess)

Route ownership (disjoint from server/gateway.py):
  GET  /api/kpis               (pure per-request ?slo=&rate=&run_id=, never mutates globals)
  GET  /api/runs
  GET  /api/runs/{run_id}
  POST /api/runs/start         (requires gateway token)
  POST /api/runs/{run_id}/finish (requires gateway token)
  POST /api/runs/{run_id}/grade  (requires gateway token)
  GET  /api/recent_runs
  GET  /api/compare
  GET  /api/hardware
  GET  /api/hardware/history
  GET  /api/engine/metrics
  GET  /api/offload
  GET  /api/engine_config      (sanitized: no secrets or personal paths)
  POST /api/engine_config      (requires gateway token)
  GET  /api/active_engine
  POST /api/active_engine      (requires gateway token)
  GET  /api/sync_rate
  POST /api/sync_rate          (requires gateway token)
  GET  /api/events             (SSE, redacted, zero prompt text by default)
  WS   /ws/telemetry           (handshake guard before accept(); mutating cmds token-gated)
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import csv
import ctypes
import ctypes.wintypes as wt
import inspect
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, AsyncIterator, Protocol

import httpx
import psutil
from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from server.metrics_core import (
    DEFAULT_COST_PER_KWH_USD,
    GPU_DENSE_FP16_TC_TFLOPS,
    GPU_DENSE_FP32_TFLOPS,
    GPU_PEAK_MEM_BW_GBS,
    GPU_RIDGE_POINT_FLOP_B,
    PCIE_MEASURED_PROBE_GBS,
    SLO_PROFILES,
    SYS_RAM_PEAK_BW_GBS,
    compare_run_summaries,
    integrate_energy_joules,
    list_run_records,
    load_run_record,
    make_run_id,
    read_baseline_quant_loss,
    save_run_record,
    summarize_run_turns,
)
from server.security import redact_turn_for_log

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = REPO_ROOT / "benchmarks" / "results.csv"
DEFAULT_RUNS_DIR = REPO_ROOT / "benchmarks" / "runs"
DEFAULT_TURNS_JSONL = REPO_ROOT / "benchmarks" / "turns_v2.jsonl"
DEFAULT_BASELINES_JSON = REPO_ROOT / "benchmarks" / "baselines.json"

ALLOWED_SYNC_HZ = (1, 10, 50, 100)
DEFAULT_ENGINE_URLS: dict[str, str] = {
    "llama_cpp": os.environ.get("LLAMA_CPP_URL", "http://127.0.0.1:8080").rstrip("/"),
    "strata": os.environ.get("STRATA_URL", "http://127.0.0.1:8095").rstrip("/"),
}
ENGINE_LABELS: dict[str, str] = {
    "llama_cpp": "llama.cpp",
    "strata": "Strata PLE",
}

MODEL_ROOFLINE_PROFILES: dict[str, dict[str, float]] = {
    "qwen4-35b-a3b": {
        "active_params_b": 3.8,
        "gpu_bytes_per_tok_gb": 0.45,
        "ram_bytes_per_tok_gb": 1.70,
        "total_bytes_per_tok_gb": 2.15,
    },
    "qwen3-0.6b": {
        "active_params_b": 0.6,
        "gpu_bytes_per_tok_gb": 0.42,
        "ram_bytes_per_tok_gb": 0.0,
        "total_bytes_per_tok_gb": 0.42,
    },
    "qwen2.5:1.5b": {
        # Est. 1.54B dense params, Q4_K_M ~0.99 GB GPU-resident weights
        "active_params_b": 1.54,
        "gpu_bytes_per_tok_gb": 0.99,
        "ram_bytes_per_tok_gb": 0.0,
        "total_bytes_per_tok_gb": 0.99,
    },
    "smollm2:135m": {
        # Est. 0.135B dense params, F16 ~0.27 GB GPU-resident weights (Ollama default tag)
        "active_params_b": 0.135,
        "gpu_bytes_per_tok_gb": 0.27,
        "ram_bytes_per_tok_gb": 0.0,
        "total_bytes_per_tok_gb": 0.27,
    },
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

_PROMPT_FIELDS = frozenset(
    {"prompt", "messages", "content", "reply", "assistant_text", "reasoning_content", "tools", "arguments"}
)
_SECRET_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "gateway_token",
    "auth_token",
    "access_token",
    "secret",
    "password",
    "authorization",
    "x-api-key",
    "x_api_key",
    "key_file",
    "token_file",
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_API_KEY_FLAG_RE = re.compile(r"(?i)(--api-key(?:[=\s]+))([^\s\"']+)")
_PERSONAL_PATH_RE = re.compile(r"(?i)(?:[A-Za-z]:\\Users\\[^\\/\s\"']+|/Users/[^/\s\"']+|/home/[^/\s\"']+)(?:[\\/][^\s\"']*)?")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


# ---------------------------------------------------------------------------
# Exact mount contract (docs/swarm/CONTRACTS_GATEWAY.md Section 2)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Redaction & sanitization helpers
# ---------------------------------------------------------------------------

def _is_secret_key(key: str) -> bool:
    low = key.strip().lower()
    if low == "token":
        return True
    return any(sub in low for sub in _SECRET_KEY_SUBSTRINGS)


def _sanitize_string(value: str, *, redact_paths: bool = False) -> str:
    cleaned = _BEARER_RE.sub("Bearer <redacted>", value)
    cleaned = _API_KEY_FLAG_RE.sub(r"\1<redacted>", cleaned)
    if redact_paths:
        cleaned = _PERSONAL_PATH_RE.sub("<redacted_path>", cleaned)
    return cleaned


def _redact_value(value: Any, *, log_prompt_content: bool, redact_paths: bool) -> Any:
    if isinstance(value, str):
        return _sanitize_string(value, redact_paths=redact_paths)
    if isinstance(value, list):
        return [_redact_value(item, log_prompt_content=log_prompt_content, redact_paths=redact_paths) for item in value]
    if isinstance(value, dict):
        return _redact_dict(value, log_prompt_content=log_prompt_content, redact_paths=redact_paths)
    return value


def _redact_dict(record: dict[str, Any], *, log_prompt_content: bool = False, redact_paths: bool = False) -> dict[str, Any]:
    base = redact_turn_for_log(record, log_prompt_content=log_prompt_content)
    out: dict[str, Any] = {}
    for k, v in base.items():
        if _is_secret_key(str(k)):
            continue
        if not log_prompt_content and str(k) in _PROMPT_FIELDS:
            out[k] = "<redacted>"
            continue
        if not log_prompt_content and str(k) == "tool_calls" and isinstance(v, list):
            safe_calls = []
            for tc in v:
                if isinstance(tc, dict):
                    tc_copy = dict(tc)
                    if isinstance(tc_copy.get("function"), dict):
                        fn_copy = dict(tc_copy["function"])
                        if "arguments" in fn_copy:
                            fn_copy["arguments"] = "<redacted>"
                        tc_copy["function"] = fn_copy
                    safe_calls.append(tc_copy)
            out[k] = safe_calls
            continue
        if redact_paths and str(k).lower().endswith("_path"):
            out[k] = "<redacted_path>"
            continue
        out[k] = _redact_value(v, log_prompt_content=log_prompt_content, redact_paths=redact_paths)
    return out


def _sanitize_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return _redact_dict(cfg, log_prompt_content=True, redact_paths=True)


def _normalize_engine(engine: str | None, *, default: str = "llama_cpp", allowed: dict[str, str] | None = None) -> str:
    if not engine:
        if allowed and default in allowed:
            return default
        return "llama_cpp"
    key = str(engine).strip().lower().replace("-", "_").replace(".", "_")
    if key in ("llama", "llama_cpp", "llamacpp"):
        return "llama_cpp"
    if key in ("strata", "strata_ple"):
        return "strata"
    raise ValueError(f"Unsupported engine '{engine}'. Expected llama_cpp or strata.")


def _validate_run_id(run_id: str) -> str:
    raw = str(run_id or "")
    if not raw or ".." in raw or "/" in raw or "\\" in raw or not _SAFE_RUN_ID_RE.match(raw):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    return raw


def _parse_int_query(raw: str | None, *, default: int, min_val: int, max_val: int, name: str) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {name} '{raw}'. Expected integer.") from exc
    if val < min_val or val > max_val:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {name} '{val}'. Must be between {min_val} and {max_val}.",
        )
    return val


def _parse_rate(raw: str | None, *, default: float | None = None) -> float | None:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid rate '{raw}'. Expected finite number.") from exc
    if not math.isfinite(val) or val < 0.0 or val > 5.0:
        raise HTTPException(status_code=400, detail=f"Invalid rate '{val}'. Must be between 0.0 and 5.0.")
    return val


def _parse_slo(raw: str | None, *, default: str | None = None) -> str | None:
    if raw is None or raw == "":
        return default
    if raw not in SLO_PROFILES:
        valid = ", ".join(sorted(SLO_PROFILES.keys()))
        raise HTTPException(status_code=400, detail=f"Invalid slo profile '{raw}'. Expected one of: {valid}.")
    return raw


# ---------------------------------------------------------------------------
# Optional hardware readers (lazy; never initialize threads or GPU at import)
# ---------------------------------------------------------------------------

class _PdhPageFaultCounter:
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
            st = self._pdh.PdhGetFormattedCounterValue(self._pages_in, self.PDH_FMT_DOUBLE, None, ctypes.byref(val_in))
            hard_faults = round(max(0.0, float(val_in.u.doubleValue)), 1) if st == 0 and val_in.CStatus in (0, 1) else None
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


class _PdhCpuEnergyCounter:
    """Zero-subprocess non-admin Win32 PDH reader for Windows EMI RAPL package energy."""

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
            self._reason = f"PDH RAPL init error: {type(exc).__name__}"
            self._failed_at = time.perf_counter()

    def status_info(self) -> dict[str, Any]:
        return {
            "cpu_power_status": self._status,
            "cpu_power_source": "pdh_rapl_pkg" if self._ready else None,
            "cpu_power_reason": self._reason,
        }

    def read_energy_snapshot(self) -> tuple[int, int] | None:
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
                self._reason = f"PDH RAPL read error: {type(exc).__name__}"
                return None

    @classmethod
    def compute_delta(
        cls,
        start: tuple[int, int] | None,
        end: tuple[int, int] | None,
        *,
        min_dt_ms: int = 1,
    ) -> tuple[float | None, float | None]:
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


def _read_disk_space() -> list[dict[str, Any]]:
    drives: list[dict[str, Any]] = []
    if sys.platform == "win32":
        candidates = ["C:\\", "D:\\"]
        try:
            parts = psutil.disk_partitions(all=False)
            seen: set[str] = set()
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


def _read_kernel_memory() -> dict[str, Any]:
    if sys.platform != "win32":
        return {}
    try:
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

        psapi = ctypes.WinDLL("psapi")
        psapi.GetPerformanceInfo.argtypes = [ctypes.POINTER(_PERFORMANCE_INFORMATION), wt.DWORD]
        psapi.GetPerformanceInfo.restype = wt.BOOL
        pi = _PERFORMANCE_INFORMATION()
        pi.cb = ctypes.sizeof(pi)
        if not psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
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


# ---------------------------------------------------------------------------
# Concrete Default TelemetryStore (zero import-time threads or subprocesses)
# ---------------------------------------------------------------------------

class DashboardTelemetryStore:
    """Thread-safe telemetry store implementing TelemetryStore without standalone serving."""

    def __init__(
        self,
        *,
        runs_dir: Path | None = None,
        csv_path: Path | None = None,
        turns_jsonl_path: Path | None = None,
        baselines_path: Path | None = None,
        active_engine: str | None = None,
        engine_urls: dict[str, str] | None = None,
        slo_profile: str = "35b_moe",
        cost_per_kwh: float = DEFAULT_COST_PER_KWH_USD,
        ring_size: int = 240,
        log_prompt_content: bool = False,
        gpu_reader: Callable[[], dict[str, Any] | None] | None = None,
        smi_reader: Callable[[], dict[str, Any] | None] | None = None,
        cpu_energy_enabled: bool = True,
    ) -> None:
        self.runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
        self.csv_path = Path(csv_path) if csv_path is not None else Path(
            os.environ.get("LEANLLM_RESULTS_CSV", str(DEFAULT_CSV_PATH))
        )
        self.turns_jsonl_path = Path(turns_jsonl_path) if turns_jsonl_path is not None else DEFAULT_TURNS_JSONL
        self.baselines_path = Path(baselines_path) if baselines_path is not None else DEFAULT_BASELINES_JSON
        self.engine_urls: dict[str, str] = dict(engine_urls or DEFAULT_ENGINE_URLS)
        self.active_engine: str = active_engine or os.environ.get("LEANLLM_DEFAULT_ENGINE", "llama_cpp")
        self.slo_profile: str = slo_profile if slo_profile in SLO_PROFILES else "35b_moe"
        self.cost_per_kwh: float = float(cost_per_kwh)
        self.log_prompt_content: bool = bool(log_prompt_content)

        self.active_run_id: str | None = None
        self.engine_config: dict[str, Any] = {}
        self.last_engine_metrics: dict[str, Any] | None = None
        self.session_turns: list[dict[str, Any]] = []
        self.active_turns: int = 0
        self.queue_wait_ms_last: float | None = None
        self.aborted_total: int = 0
        self.engine_preemption_base: int | None = None
        self.engine_preemption_base_ts: float | None = None

        self._last_turn: dict[str, Any] | None = None
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []
        self._ws_clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

        self._state_lock = threading.Lock()
        self._sub_lock = threading.Lock()
        self._ws_lock = threading.Lock()
        self._runs_lock = threading.Lock()
        self._csv_lock = threading.Lock()
        self._turns_lock = threading.Lock()
        self._sampler_lock = threading.Lock()

        self._gpu_reader = gpu_reader
        self._smi_reader = smi_reader
        self._cpu_energy_enabled = cpu_energy_enabled
        self._nvml_state: dict[str, Any] = {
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
        self._pdh: _PdhPageFaultCounter | None = None
        self._cpu_meter: _PdhCpuEnergyCounter | None = None
        self._cpu_snap_prev: tuple[int, int] | None = None

        self._stop = threading.Event()
        self._hot_thread: threading.Thread | None = None
        self._slow_thread: threading.Thread | None = None
        self._started = False
        self._mode: str = "auto"
        self._target_hz: int = 10
        self._effective_hz: float = 0.0
        self._seq: int = 0
        self._disk_prev: dict[str, Any] = {
            "ts": 0.0,
            "read_bytes": 0,
            "write_bytes": 0,
            "read_count": 0,
            "write_count": 0,
        }
        self._slow_cache: dict[str, Any] = {
            "pcie_tx_mbs": None,
            "pcie_rx_mbs": None,
            "hard_page_faults_s": None,
            "page_reads_s": None,
            "cpu_power_w": None,
            "cpu_power_status": "unavailable",
            "cpu_power_source": None,
            "cpu_power_reason": "CPU power sensor not sampled yet",
            "drives": [],
        }
        self._snapshot: dict[str, Any] = {}
        self._ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=ring_size)
        self._power_ring: collections.deque[tuple[float, float | None, float | None]] = collections.deque(maxlen=3600)

    # --- TelemetryStore Protocol methods ---

    def energy_between(self, t_start_mono: float, t_end_mono: float) -> dict[str, float | None]:
        """Integrate real sampled GPU/CPU power (W) over [t_start_mono, t_end_mono] into joules.

        Returns None (never 0) when no fresh real sample exists within <= 2.0 s of t_end_mono.
        """
        dt = float(t_end_mono) - float(t_start_mono)
        if not math.isfinite(dt) or dt <= 0.0:
            return {"gpu_energy_j": None, "cpu_energy_j": None}
        with self._state_lock:
            samples = list(self._power_ring)

        def _integrate(channel_idx: int) -> float | None:
            pts = [(ts, row[channel_idx]) for row in samples for ts in (row[0],) if row[channel_idx] is not None and row[channel_idx] >= 0.0]
            if not pts:
                return None
            in_win = [(ts, float(val)) for ts, val in pts if t_start_mono <= ts <= t_end_mono]
            if len(in_win) >= 2:
                return integrate_energy_joules(in_win)
            # Short request fallback: freshest real reading within <= 2.0 s of t_end_mono
            fresh = [p for p in pts if abs(float(t_end_mono) - p[0]) <= 2.0]
            if not fresh:
                return None
            # Prefer samples at or before t_end_mono, closest to t_end_mono
            chosen = min(fresh, key=lambda p: (0 if p[0] <= t_end_mono else 1, abs(float(t_end_mono) - p[0])))
            return round(float(chosen[1]) * dt, 4)

        return {"gpu_energy_j": _integrate(1), "cpu_energy_j": _integrate(2)}

    def latest_hardware(self) -> dict[str, Any]:
        if not self._snapshot:
            snap = self._sample_hardware()
            self._commit_snapshot(snap)
        return dict(self._snapshot)

    def hardware_history(self, limit: int) -> list[dict[str, Any]]:
        safe_limit = max(1, min(240, int(limit)))
        with self._state_lock:
            items = list(self._ring)
        return items[-safe_limit:]

    def sync_info(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "target_hz": self._target_hz,
            "effective_hz": round(self._effective_hz, 1),
            "sample_us": self._snapshot.get("sample_us"),
            "seq": self._seq,
        }

    def set_sync_mode(self, mode: str) -> dict[str, Any]:
        clean = str(mode).strip().lower()
        if clean == "auto":
            self._mode = "auto"
        else:
            try:
                hz = int(clean)
            except ValueError as exc:
                raise ValueError(f"Invalid sync mode '{mode}'. Use auto, 1, 10, 50, or 100.") from exc
            if hz not in ALLOWED_SYNC_HZ:
                raise ValueError(f"Unsupported Hz '{hz}'. Use 1, 10, 50, 100, or auto.")
            self._mode = str(hz)
            self._target_hz = hz
        return self.sync_info()

    def record_turn(self, event: dict[str, Any], *, run_id: str | None = None) -> None:
        safe_event = _redact_dict(dict(event), log_prompt_content=self.log_prompt_content)
        target_run = run_id or safe_event.get("run_id") or self.active_run_id
        if target_run:
            safe_event["run_id"] = str(target_run)
        safe_event.setdefault("timestamp", datetime.now(timezone.utc).isoformat())

        with self._state_lock:
            self._last_turn = safe_event
            self.session_turns.append(safe_event)
            if len(self.session_turns) > 500:
                self.session_turns = self.session_turns[-500:]
            if safe_event.get("turn_status") == "cancelled" or safe_event.get("aborted"):
                self.aborted_total += 1
            if safe_event.get("queue_wait_ms") is not None:
                try:
                    self.queue_wait_ms_last = float(safe_event["queue_wait_ms"])
                except (TypeError, ValueError):
                    pass

        if os.environ.get("LEANLLM_DISABLE_CSV_LOG") != "1":
            with self._turns_lock:
                self.turns_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.turns_jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(safe_event, separators=(",", ":")) + "\n")
            if target_run and _SAFE_RUN_ID_RE.match(str(target_run)):
                sidecar = _run_turns_jsonl_path(self.runs_dir, str(target_run))
                with self._runs_lock:
                    sidecar.parent.mkdir(parents=True, exist_ok=True)
                    with sidecar.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(safe_event, separators=(",", ":")) + "\n")

        self.publish_event({"type": "turn_done", **safe_event})

    def publish_event(self, event: dict[str, Any]) -> None:
        safe_event = _redact_dict(dict(event), log_prompt_content=self.log_prompt_content)
        if safe_event.get("type") in ("turn_done", "turn_error"):
            with self._state_lock:
                self._last_turn = safe_event
        with self._sub_lock:
            subs = list(self._subscribers)
        for q in subs:
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(safe_event)
        self._schedule_ws_broadcast(json.dumps(safe_event, separators=(",", ":")))

    def last_turn(self) -> dict[str, Any] | None:
        with self._state_lock:
            return dict(self._last_turn) if self._last_turn is not None else None

    def get_active_run_id(self) -> str | None:
        with self._state_lock:
            return self.active_run_id

    def start_sampler(self) -> None:
        with self._sampler_lock:
            with contextlib.suppress(RuntimeError):
                self._loop = asyncio.get_running_loop()
            if self._started:
                return
            self._stop.clear()
            with contextlib.suppress(Exception):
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
            self._slow_cache["drives"] = _read_disk_space()
            self._commit_snapshot(self._sample_hardware())
            self._hot_thread = threading.Thread(target=self._run_hot, name="leanllm-dash-hw-hot", daemon=True)
            self._slow_thread = threading.Thread(target=self._run_slow, name="leanllm-dash-hw-slow", daemon=True)
            self._started = True
            self._hot_thread.start()
            self._slow_thread.start()

    def stop_sampler(self) -> None:
        with self._sampler_lock:
            self._stop.set()
            hot = self._hot_thread
            slow = self._slow_thread
            self._hot_thread = None
            self._slow_thread = None
            self._started = False
        if hot is not None:
            hot.join(timeout=1.5)
        if slow is not None:
            slow.join(timeout=1.5)
        with self._sampler_lock:
            if self._pdh is not None:
                self._pdh.close()
                self._pdh = None
            if self._cpu_meter is not None:
                self._cpu_meter.close()
                self._cpu_meter = None
            self._loop = None

    # --- Subscriber & WebSocket fan-out helpers ---

    def set_event_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._loop = loop

    def add_subscriber(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def remove_subscriber(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def add_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws_clients.add(ws)

    def remove_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws_clients.discard(ws)

    def has_ws_clients(self) -> bool:
        with self._ws_lock:
            return bool(self._ws_clients)

    def _schedule_ws_broadcast(self, text: str) -> None:
        with self._ws_lock:
            has_clients = bool(self._ws_clients)
        loop = self._loop
        if not has_clients or loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            loop.create_task(self.broadcast_ws_text(text))
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(asyncio.create_task, self.broadcast_ws_text(text))

    async def broadcast_ws_text(self, text: str) -> None:
        with self._ws_lock:
            clients = list(self._ws_clients)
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
                    self._ws_clients.discard(ws)

    def cpu_energy_status(self) -> dict[str, Any]:
        if not self._cpu_energy_enabled:
            return {
                "cpu_power_status": "unavailable",
                "cpu_power_source": None,
                "cpu_power_reason": "CPU energy sensor disabled",
            }
        if self._cpu_meter is None:
            self._cpu_meter = _PdhCpuEnergyCounter()
        return self._cpu_meter.status_info()

    def read_recent_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        target = self.csv_path
        if not target.exists() or target.stat().st_size == 0:
            return []
        with self._csv_lock:
            with target.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        recent = rows[-limit:][::-1]

        def _conv_num(val: str | None) -> float | None:
            if val is None or val == "":
                return None
            try:
                return float(val)
            except ValueError:
                return None

        normalized: list[dict[str, Any]] = []
        for r in recent:
            ctx_val = _conv_num(r.get("ctx"))
            p_tok = _conv_num(r.get("prompt_tokens"))
            c_tok = _conv_num(r.get("completion_tokens"))
            tc = _conv_num(r.get("tool_calls"))
            normalized.append({
                "timestamp": r.get("timestamp", ""),
                "engine": r.get("engine", ""),
                "model": r.get("model", ""),
                "quant": r.get("quant", ""),
                "kv": r.get("kv", ""),
                "ctx": int(ctx_val) if ctx_val is not None else None,
                "stream": r.get("stream", ""),
                "ttft_ms": _conv_num(r.get("ttft_ms")),
                "tpot_ms": _conv_num(r.get("tpot_ms")),
                "prefill_tps": _conv_num(r.get("prefill_tps")),
                "decode_tps": _conv_num(r.get("decode_tps")),
                "prompt_tokens": int(p_tok) if p_tok is not None else None,
                "completion_tokens": int(c_tok) if c_tok is not None else None,
                "tool_calls": int(tc) if tc is not None else None,
                "vram_used_mb": _conv_num(r.get("vram_used_mb")),
                "vram_total_mb": _conv_num(r.get("vram_total_mb")),
                "gpu_util_pct": _conv_num(r.get("gpu_util_pct")),
                "gpu_temp_c": _conv_num(r.get("gpu_temp_c")),
                "ram_used_gb": _conv_num(r.get("ram_used_gb")),
                "source": r.get("source", "proxy"),
            })
        return normalized

    # --- Internal GPU/host sampling ---

    def _ensure_nvml(self) -> bool:
        st = self._nvml_state
        if st["failed"]:
            if (time.perf_counter() - st.get("failed_at", 0.0)) < 30.0:
                return False
            st["failed"] = False
            st["initialized"] = False
        if st["initialized"]:
            return True
        try:
            import pynvml  # type: ignore[import-untyped]

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            power_limit_w = None
            with contextlib.suppress(Exception):
                power_limit_w = round(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1)
            driver_version = None
            with contextlib.suppress(Exception):
                raw_drv = pynvml.nvmlSystemGetDriverVersion()
                driver_version = raw_drv.decode("utf-8", errors="replace") if isinstance(raw_drv, bytes) else str(raw_drv)
            st.update({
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
            st["failed"] = True
            st["initialized"] = False
            st["failed_at"] = time.perf_counter()
            return False

    def _read_gpu_pynvml(self) -> dict[str, Any] | None:
        if self._gpu_reader is not None:
            return self._gpu_reader()
        if not self._ensure_nvml():
            return None
        try:
            pynvml = self._nvml_state["module"]
            handle = self._nvml_state["handle"]
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            used_mb = round(mem.used / (1024 * 1024))
            total_mb = round(mem.total / (1024 * 1024))
            power_w = None
            with contextlib.suppress(Exception):
                power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)
            sm_clock = None
            mem_clock = None
            with contextlib.suppress(Exception):
                sm_clock = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
                mem_clock = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
            pcie_gen = None
            pcie_width = None
            with contextlib.suppress(Exception):
                pcie_gen = int(pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle))
                pcie_width = int(pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle))
            return {
                "gpu_name": self._nvml_state["gpu_name"] or "NVIDIA GPU",
                "driver_version": self._nvml_state["driver_version"],
                "vram_used_mb": used_mb,
                "vram_total_mb": total_mb,
                "vram_free_mb": max(0, total_mb - used_mb),
                "vram_display": f"{used_mb}/{total_mb} MiB",
                "gpu_util_pct": int(util.gpu),
                "mem_ctrl_util_pct": int(util.memory),
                "gpu_temp_c": round(float(temp), 1),
                "gpu_power_w": power_w,
                "gpu_power_limit_w": self._nvml_state["power_limit_w"],
                "sm_clock_mhz": sm_clock,
                "mem_clock_mhz": mem_clock,
                "pcie_gen": pcie_gen,
                "pcie_width": pcie_width,
                "gpu_source": "pynvml",
                "reason": None,
            }
        except Exception:
            self._nvml_state["failed"] = True
            self._nvml_state["initialized"] = False
            self._nvml_state["failed_at"] = time.perf_counter()
            return None

    def _read_gpu_smi(self) -> dict[str, Any] | None:
        if self._smi_reader is not None:
            return self._smi_reader()
        now = time.perf_counter()
        if self._nvml_state["last_smi"] is not None and (now - self._nvml_state["last_smi_ts"]) < 0.8:
            return self._nvml_state["last_smi"]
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
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) < 5:
                return None
            used_mb = round(float(parts[1]))
            total_mb = round(float(parts[2]))
            res = {
                "gpu_name": parts[0],
                "vram_used_mb": used_mb,
                "vram_total_mb": total_mb,
                "vram_free_mb": max(0, total_mb - used_mb),
                "vram_display": f"{used_mb}/{total_mb} MiB",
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
                "reason": None,
            }
            self._nvml_state["last_smi"] = res
            self._nvml_state["last_smi_ts"] = now
            return res
        except Exception:
            return None

    def _read_pcie_throughput(self) -> tuple[float | None, float | None]:
        if self._gpu_reader is not None or not self._nvml_state["initialized"]:
            return None, None
        try:
            pynvml = self._nvml_state["module"]
            handle = self._nvml_state["handle"]
            tx_kb = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES)
            rx_kb = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_RX_BYTES)
            return round(tx_kb / 1024.0, 2), round(rx_kb / 1024.0, 2)
        except Exception:
            return None, None

    def _sample_hardware(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        gpu = self._read_gpu_pynvml() or self._read_gpu_smi()
        if gpu is None:
            gpu = {
                "gpu_name": "unavailable",
                "vram_used_mb": None,
                "vram_total_mb": None,
                "vram_free_mb": None,
                "vram_display": "N/A",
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
                "reason": "GPU telemetry unavailable (NVML and nvidia-smi not available)",
            }

        try:
            vm = psutil.virtual_memory()
            ram_used_gb: float | None = round(vm.used / (1024 ** 3), 2)
            ram_total_gb: float | None = round(vm.total / (1024 ** 3), 2)
            ram_avail_gb: float | None = round(vm.available / (1024 ** 3), 2)
            ram_pct: float | None = round(float(vm.percent), 1)
            ram_reason: str | None = None
        except Exception as exc:
            ram_used_gb = None
            ram_total_gb = None
            ram_avail_gb = None
            ram_pct = None
            ram_reason = f"Host memory unavailable: {type(exc).__name__}"

        try:
            cpu_pct: float | None = round(float(psutil.cpu_percent(interval=None)), 1)
        except Exception:
            cpu_pct = None

        kernel = _read_kernel_memory()
        disk_read_mbs: float | None = None
        disk_write_mbs: float | None = None
        disk_read_iops: int | None = None
        disk_write_iops: int | None = None
        with contextlib.suppress(Exception):
            dio = psutil.disk_io_counters(perdisk=False)
            now = time.perf_counter()
            if dio is not None and self._disk_prev["ts"] > 0.0:
                dt = now - self._disk_prev["ts"]
                if dt > 0.0005:
                    disk_read_mbs = round((max(0, dio.read_bytes - self._disk_prev["read_bytes"]) / (1024 * 1024)) / dt, 2)
                    disk_write_mbs = round((max(0, dio.write_bytes - self._disk_prev["write_bytes"]) / (1024 * 1024)) / dt, 2)
                    disk_read_iops = round(max(0, dio.read_count - self._disk_prev["read_count"]) / dt)
                    disk_write_iops = round(max(0, dio.write_count - self._disk_prev["write_count"]) / dt)
            if dio is not None:
                self._disk_prev.update({
                    "ts": now,
                    "read_bytes": dio.read_bytes,
                    "write_bytes": dio.write_bytes,
                    "read_count": dio.read_count,
                    "write_count": dio.write_count,
                })

        sc = self._slow_cache
        sample_us = round((time.perf_counter() - t0) * 1_000_000)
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
            "ram_display": f"{ram_used_gb}/{ram_total_gb} GiB" if ram_used_gb is not None else "N/A",
            "ram_reason": ram_reason,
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

    def _compute_target_hz(self) -> int:
        if self._mode != "auto":
            return int(self._mode)
        if self.active_turns > 0:
            return 100
        if self.has_ws_clients():
            return 10
        return 2

    def _commit_snapshot(self, snap: dict[str, Any]) -> None:
        with self._state_lock:
            self._seq += 1
            snap["seq"] = self._seq
            snap["target_hz"] = self._target_hz
            snap["effective_hz"] = round(self._effective_hz, 1)
            snap["sync_mode"] = self._mode
            snap["active_turns"] = self.active_turns
            snap["active_engine"] = self.active_engine
            self._snapshot = snap
            self._ring.append({
                "seq": self._seq,
                "vram_used_mb": snap.get("vram_used_mb"),
                "gpu_util_pct": snap.get("gpu_util_pct"),
                "cpu_pct": snap.get("cpu_pct"),
                "disk_read_mbs": snap.get("disk_read_mbs"),
                "disk_write_mbs": snap.get("disk_write_mbs"),
            })
            gpu_pw = snap.get("gpu_power_w")
            cpu_pw = snap.get("cpu_power_w")
            if gpu_pw is not None or cpu_pw is not None:
                self._power_ring.append((
                    time.perf_counter(),
                    float(gpu_pw) if gpu_pw is not None else None,
                    float(cpu_pw) if cpu_pw is not None else None,
                ))
        if self.has_ws_clients():
            self._schedule_ws_broadcast(json.dumps({"type": "hw", "data": snap}, separators=(",", ":")))

    def _run_slow(self) -> None:
        last_drive_ts = 0.0
        if self._pdh is None and sys.platform == "win32":
            self._pdh = _PdhPageFaultCounter()
        cpu_meter = None
        if self._cpu_energy_enabled:
            if self._cpu_meter is None:
                self._cpu_meter = _PdhCpuEnergyCounter()
            cpu_meter = self._cpu_meter
        while not self._stop.is_set():
            now = time.perf_counter()
            tx, rx = self._read_pcie_throughput()
            hard_pf, page_rd = self._pdh.read() if self._pdh is not None else (None, None)
            cpu_power_w = self._slow_cache.get("cpu_power_w")
            if cpu_meter is not None:
                cur_snap = cpu_meter.read_energy_snapshot()
                if cur_snap is not None:
                    if self._cpu_snap_prev is not None:
                        _, calc_w = _PdhCpuEnergyCounter.compute_delta(self._cpu_snap_prev, cur_snap, min_dt_ms=100)
                        if calc_w is not None:
                            cpu_power_w = calc_w
                            self._cpu_snap_prev = cur_snap
                        elif cur_snap[1] < self._cpu_snap_prev[1] or cur_snap[0] < self._cpu_snap_prev[0]:
                            self._cpu_snap_prev = cur_snap
                    else:
                        self._cpu_snap_prev = cur_snap
                cpu_info = cpu_meter.status_info()
            else:
                cpu_info = {
                    "cpu_power_status": "unavailable",
                    "cpu_power_source": None,
                    "cpu_power_reason": "CPU energy sensor disabled",
                }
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
            snap = self._sample_hardware()
            win_ticks += 1
            now = time.perf_counter()
            elapsed = now - win_start
            if elapsed >= 0.5:
                self._effective_hz = win_ticks / elapsed
                win_start = now
                win_ticks = 0
            self._commit_snapshot(snap)
            next_tick += interval
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                self._stop.wait(sleep_for)
            else:
                next_tick = time.perf_counter()


# ---------------------------------------------------------------------------
# Internal router state wrapper (works with ANY TelemetryStore implementation)
# ---------------------------------------------------------------------------

class _FallbackPubSub:
    """Used only if an injected TelemetryStore implements strictly the 10 protocol methods."""

    def __init__(self) -> None:
        self._subs: list[asyncio.Queue[dict[str, Any]]] = []
        self._ws: set[WebSocket] = set()
        self._sub_lock = threading.Lock()
        self._ws_lock = threading.Lock()

    def add_subscriber(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._sub_lock:
            self._subs.append(q)
        return q

    def remove_subscriber(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._sub_lock:
            if q in self._subs:
                self._subs.remove(q)

    def add_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws.add(ws)

    def remove_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws.discard(ws)

    def publish(self, evt: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subs)
        for q in subs:
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(evt)

    async def broadcast_ws_text(self, text: str) -> None:
        with self._ws_lock:
            clients = list(self._ws)
        dead: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        if dead:
            with self._ws_lock:
                for ws in dead:
                    self._ws.discard(ws)


def _run_turns_jsonl_path(runs_dir: Path, run_id: str) -> Path:
    return runs_dir / f"{Path(run_id).name}.turns.jsonl"


def _merge_sidecar_turns(runs_dir: Path, rec: dict[str, Any]) -> dict[str, Any]:
    run_id = rec.get("run_id")
    if not run_id:
        return rec
    sidecar = _run_turns_jsonl_path(runs_dir, str(run_id))
    if not sidecar.is_file():
        return rec
    merged = list(rec.get("turns") or [])
    seen_ids: set[str] = {str(t["turn_id"]) for t in merged if isinstance(t, dict) and t.get("turn_id")}
    try:
        lines = sidecar.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rec
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            turn = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(turn, dict):
            continue
        tid = turn.get("turn_id")
        if tid:
            tid_s = str(tid)
            if tid_s in seen_ids:
                continue
            seen_ids.add(tid_s)
        merged.append(turn)
    out = dict(rec)
    out["turns"] = merged
    return out


def _load_run_with_turns(runs_dir: Path, run_id: str) -> dict[str, Any] | None:
    rec = load_run_record(runs_dir, run_id)
    if rec is None:
        return None
    return _merge_sidecar_turns(runs_dir, rec)


def _list_runs_with_turns(runs_dir: Path) -> list[dict[str, Any]]:
    return [_merge_sidecar_turns(runs_dir, rec) for rec in list_run_records(runs_dir)]


def _clear_sidecar_turns(runs_dir: Path, run_id: str) -> None:
    sidecar = _run_turns_jsonl_path(runs_dir, run_id)
    with contextlib.suppress(OSError):
        if sidecar.is_file():
            sidecar.unlink()


def _roofline_profile_for_model(model_name: str | None) -> tuple[str | None, dict[str, float] | None]:
    raw = (model_name or "").strip()
    if not raw:
        return None, None
    canon = raw.lower().replace("_", "-").replace(":", "-")
    if "qwen4-35b-a3b" in canon or ("qwen4" in canon and "35b" in canon):
        return "qwen4-35b-a3b", MODEL_ROOFLINE_PROFILES["qwen4-35b-a3b"]
    if "qwen3-0.6b" in canon or "0.6b" in canon:
        return "qwen3-0.6b", MODEL_ROOFLINE_PROFILES["qwen3-0.6b"]
    if "qwen2.5-1.5b" in canon:
        return "qwen2.5:1.5b", MODEL_ROOFLINE_PROFILES["qwen2.5:1.5b"]
    if "smollm2-135m" in canon:
        return "smollm2:135m", MODEL_ROOFLINE_PROFILES["smollm2:135m"]
    return None, None


def _create_router_state(deps: DashboardDeps) -> dict[str, Any]:
    store = deps.store
    return {
        "runs_dir": getattr(store, "runs_dir", DEFAULT_RUNS_DIR),
        "csv_path": getattr(store, "csv_path", DEFAULT_CSV_PATH),
        "baselines_path": getattr(store, "baselines_path", DEFAULT_BASELINES_JSON),
        "engine_urls": dict(getattr(store, "engine_urls", DEFAULT_ENGINE_URLS)),
        "active_engine": getattr(store, "active_engine", "llama_cpp"),
        "slo_profile": getattr(store, "slo_profile", "35b_moe"),
        "cost_per_kwh": float(getattr(store, "cost_per_kwh", DEFAULT_COST_PER_KWH_USD)),
        "engine_config": dict(getattr(store, "engine_config", {})),
        "active_run_id": store.get_active_run_id(),
        "runs_lock": getattr(store, "_runs_lock", threading.Lock()),
        "preemption_base": None,
        "preemption_base_ts": None,
        "pubsub": _FallbackPubSub(),
    }


def _resolve_engine_online(
    backend_info: dict[str, Any],
    eng: dict[str, Any],
    last_turn: dict[str, Any] | None = None,
) -> bool:
    engine_alive = backend_info.get("engine_alive")
    if isinstance(engine_alive, bool):
        return engine_alive
    if eng.get("status") == "online":
        return True
    bt = str(backend_info.get("backend_type") or "").strip().lower()
    if bt in ("ollama", "openai") and engine_alive is None:
        if isinstance(last_turn, dict):
            code = last_turn.get("status_code")
            if code in (502, 503):
                return False
            if last_turn.get("turn_status") == "ok" or code == 200:
                ts_raw = last_turn.get("ts_utc") or last_turn.get("timestamp")
                if isinstance(ts_raw, str) and ts_raw:
                    with contextlib.suppress(ValueError):
                        parsed = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=timezone.utc)
                        if (datetime.now(timezone.utc) - parsed).total_seconds() <= 120.0:
                            return True
        if backend_info.get("context_limit_known") is True:
            return True
    return False


def _build_offload_snapshot(
    hw: dict[str, Any],
    eng: dict[str, Any],
    *,
    active_engine: str,
    engine_config: dict[str, Any],
    engine_online: bool | None = None,
) -> dict[str, Any]:
    cfg = _sanitize_config(engine_config)
    return {
        "engine": active_engine,
        "engine_online": (eng.get("status") == "online") if engine_online is None else bool(engine_online),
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


# ---------------------------------------------------------------------------
# Router Factory (exact CONTRACTS_GATEWAY.md Section 2 signature)
# ---------------------------------------------------------------------------

def create_dashboard_router(deps: DashboardDeps) -> APIRouter:
    """Create the FastAPI APIRouter mounted at prefix '' by server/gateway.py."""
    router = APIRouter()
    store = deps.store
    rstate = _create_router_state(deps)

    def _get_runs_dir() -> Path:
        return Path(getattr(store, "runs_dir", rstate["runs_dir"]))

    def _get_baselines_path() -> Path:
        return Path(getattr(store, "baselines_path", rstate["baselines_path"]))

    def _get_active_engine() -> str:
        return str(getattr(store, "active_engine", rstate["active_engine"]))

    def _set_active_engine(val: str) -> None:
        rstate["active_engine"] = val
        if hasattr(store, "active_engine"):
            store.active_engine = val

    def _get_slo_profile() -> str:
        val = str(getattr(store, "slo_profile", rstate["slo_profile"]))
        return val if val in SLO_PROFILES else "35b_moe"

    def _set_slo_profile(val: str) -> None:
        rstate["slo_profile"] = val
        if hasattr(store, "slo_profile"):
            store.slo_profile = val

    def _get_cost_per_kwh() -> float:
        return float(getattr(store, "cost_per_kwh", rstate["cost_per_kwh"]))

    def _set_cost_per_kwh(val: float) -> None:
        rstate["cost_per_kwh"] = val
        if hasattr(store, "cost_per_kwh"):
            store.cost_per_kwh = val

    def _get_engine_config() -> dict[str, Any]:
        cfg = getattr(store, "engine_config", rstate["engine_config"])
        return _sanitize_config(cfg if isinstance(cfg, dict) else {})

    def _set_engine_config(cfg: dict[str, Any]) -> dict[str, Any]:
        sanitized = _sanitize_config(cfg)
        rstate["engine_config"] = sanitized
        if hasattr(store, "engine_config"):
            store.engine_config = sanitized
        return sanitized

    def _get_active_run_id() -> str | None:
        return store.get_active_run_id() or rstate["active_run_id"]

    def _set_active_run_id(run_id: str | None) -> None:
        rstate["active_run_id"] = run_id
        if hasattr(store, "active_run_id"):
            store.active_run_id = run_id

    def _get_session_turns() -> list[dict[str, Any]]:
        turns = getattr(store, "session_turns", None)
        return list(turns) if isinstance(turns, list) else []

    def _get_recent_runs(limit: int) -> list[dict[str, Any]]:
        if hasattr(store, "read_recent_runs"):
            return store.read_recent_runs(limit=limit)
        csv_path = Path(rstate["csv_path"])
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            return []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        return rows[-limit:][::-1]

    def _publish(event: dict[str, Any]) -> None:
        safe = _redact_dict(event, log_prompt_content=deps.log_prompt_content)
        store.publish_event(safe)
        if not hasattr(store, "add_subscriber"):
            rstate["pubsub"].publish(safe)

    async def _broadcast_ws(event: dict[str, Any]) -> None:
        safe = _redact_dict(event, log_prompt_content=deps.log_prompt_content)
        text = json.dumps(safe, separators=(",", ":"))
        if hasattr(store, "broadcast_ws_text"):
            await store.broadcast_ws_text(text)
        else:
            await rstate["pubsub"].broadcast_ws_text(text)

    async def _dep_require_auth(request: Request) -> None:
        res = deps.require_auth(request)
        if inspect.isawaitable(res):
            await res

    async def _dep_require_read_auth(request: Request) -> None:
        res = deps.require_read_auth(request)
        if inspect.isawaitable(res):
            await res

    async def _safe_engine_metrics() -> dict[str, Any]:
        try:
            data = await deps.get_engine_metrics()
            if isinstance(data, dict):
                if hasattr(store, "last_engine_metrics"):
                    store.last_engine_metrics = data
                return _redact_dict(data, log_prompt_content=deps.log_prompt_content, redact_paths=True)
        except Exception as exc:
            return {
                "status": "offline",
                "engine": _get_active_engine(),
                "error": _sanitize_string(type(exc).__name__, redact_paths=True),
                "reason": "Engine metrics callback failed",
            }
        return {"status": "offline", "engine": _get_active_engine(), "reason": "No metrics returned"}

    def _select_scoped_turns(
        run_id: str | None = None,
        *,
        backend_type: str | None = None,
    ) -> dict[str, Any]:
        runs_dir = _get_runs_dir()
        if run_id:
            rec = _load_run_with_turns(runs_dir, run_id)
            if rec is not None:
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

        active_id = _get_active_run_id()
        if active_id:
            rec = _load_run_with_turns(runs_dir, active_id)
            if rec is not None:
                return {
                    "run_id": rec.get("run_id"),
                    "label": rec.get("label") or rec.get("run_id"),
                    "fingerprint": rec.get("fingerprint") or {},
                    "turns": list(rec.get("turns") or []),
                    "wall_window_s": rec.get("wall_window_s"),
                    "timestamp": rec.get("finished_at") or rec.get("started_at"),
                    "is_legacy": False,
                    "excluded_rows": 0,
                    "status": rec.get("status", "running"),
                }

        session_turns = _get_session_turns()
        if session_turns:
            active_eng = _get_active_engine()
            eng_label = ENGINE_LABELS.get(active_eng, active_eng)
            bt_low = (backend_type or "").strip().lower()

            def _turn_matches(t: dict[str, Any]) -> bool:
                t_bt = str(t.get("backend_type") or "").strip().lower()
                t_eng = str(t.get("engine") or "").strip()
                if bt_low and t_bt:
                    return t_bt == bt_low
                if t_eng:
                    return t_eng == eng_label or t_eng.lower() == bt_low or t_eng.lower() == active_eng
                return True

            matching = [t for t in session_turns if _turn_matches(t)]
            if matching:
                latest = matching[-1]
                sig = (latest.get("engine") or latest.get("backend_type"), latest.get("model"), latest.get("quant"), latest.get("kv"))
                scoped = [
                    t for t in matching
                    if (t.get("engine") or t.get("backend_type"), t.get("model"), t.get("quant"), t.get("kv")) == sig
                ]
                return {
                    "run_id": None,
                    "label": f"Session ({sig[1] or eng_label})",
                    "fingerprint": {"engine": sig[0], "model": sig[1], "quant": sig[2], "kv": sig[3]},
                    "turns": scoped,
                    "wall_window_s": None,
                    "timestamp": latest.get("timestamp"),
                    "is_legacy": False,
                    "excluded_rows": len(session_turns) - len(scoped),
                    "status": "session",
                }

        for rec in _list_runs_with_turns(runs_dir):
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

        rows = _get_recent_runs(500)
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

    def _compute_kpis(
        *,
        slo_override: str | None = None,
        rate_override: float | None = None,
        run_id: str | None = None,
        eng_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pure KPI calculation; NEVER mutates global/store slo_profile or cost_per_kwh."""
        now_iso = datetime.now(timezone.utc).isoformat()
        profile_key = slo_override if slo_override is not None else _get_slo_profile()
        prof = SLO_PROFILES[profile_key]
        slo_ttft = float(prof["ttft_ms"])
        slo_itl = float(prof["itl_ms"])
        kwh_rate = float(rate_override if rate_override is not None else _get_cost_per_kwh())

        hw = store.latest_hardware()
        hw_ts = hw.get("timestamp") or now_iso
        eng = eng_snapshot if eng_snapshot is not None else (getattr(store, "last_engine_metrics", None) or {})
        backend_info = _redact_dict(deps.get_backend_info() or {}, log_prompt_content=True, redact_paths=True)
        engine_alive = backend_info.get("engine_alive")
        eng_online = _resolve_engine_online(backend_info, eng, store.last_turn())
        active_backend_type = backend_info.get("backend_type") or _get_active_engine()

        scope = _select_scoped_turns(run_id=run_id, backend_type=backend_info.get("backend_type"))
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

        if is_legacy or gp["goodput_tps"] is None:
            gp_reason = "Legacy CSV lacks busy_ms" if is_legacy else "No SLO turns with busy_ms in scope"
            gp_kpi: dict[str, Any] = {
                "value": None,
                "unit": "tok/s",
                "tag": "na",
                "sub": "Legacy CSV lacks busy_ms" if is_legacy else "No SLO turns with busy_ms",
                "reason": gp_reason,
                "n": n_turns,
                "slo_breakdown": summary["slo_breakdown"] if not is_legacy else None,
                "timestamp": scope_ts,
            }
        else:
            gp_kpi = {
                "value": gp["goodput_tps"],
                "unit": "tok/s",
                "tag": "measured" if eng_online else "stale",
                "sub": f"{gp['slo_pass']}/{gp['slo_total']} SLO · out {gp['output_tps']} tok/s",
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

        if is_legacy:
            slo_pass_n = slo_fail_ttft = slo_fail_itl = slo_fail_both = slo_fail_missing = 0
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
                    conds = ["ttft", "itl"]
                elif ft:
                    slo_fail_ttft += 1
                    conds = ["ttft"]
                elif fi:
                    slo_fail_itl += 1
                    conds = ["itl"]
                else:
                    slo_pass_n += 1
                    continue
                legacy_failures.append({
                    "index": idx,
                    "turn_id": t.get("turn_id"),
                    "task_name": t.get("task_name"),
                    "failed_conditions": conds,
                    "ttft_ms": float(t["ttft_ms"]),
                    "itl_ms": float(t["tpot_ms"]),
                    "tpot_ms": float(t["tpot_ms"]),
                    "itl_metric": "tpot_ms",
                })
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

        ttft_tag = ("measured" if eng_online else "stale") if ttft_b["p99"] is not None else "na"
        ttft_conf = "low confidence" if ttft_b["low_confidence_p99"] else "verified n>=100"
        itl_tag = ("measured" if eng_online else "stale") if itl_b["p99"] is not None else "na"
        itl_conf = "low confidence" if itl_b["low_confidence_p99"] else "verified n>=100"

        aborted_total = int(getattr(store, "aborted_total", 0))
        q_wait_last = getattr(store, "queue_wait_ms_last", None)

        if eng_online:
            deferred_live = int(eng["requests_deferred"]) if eng.get("requests_deferred") is not None else None
            if q_wait_last is not None:
                queue_kpi: dict[str, Any] = {
                    "value": round(float(q_wait_last), 2),
                    "unit": "ms",
                    "tag": "measured",
                    "sub": f"TTFT−prompt_ms · def:{deferred_live if deferred_live is not None else '?'}",
                    "n": len(_get_session_turns()),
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
                batch_kpi: dict[str, Any] = {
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
                if rstate["preemption_base"] is None or cur_p < rstate["preemption_base"]:
                    rstate["preemption_base"] = cur_p
                    rstate["preemption_base_ts"] = now_mono
                elapsed_min = max(1.0 / 60.0, (now_mono - (rstate["preemption_base_ts"] or now_mono)) / 60.0)
                preempt_kpi: dict[str, Any] = {
                    "value": round((cur_p - rstate["preemption_base"]) / elapsed_min, 2),
                    "unit": "/min",
                    "tag": "live",
                    "sub": f"KV preempt: {cur_p} · aborted: {aborted_total} (excl.)",
                    "kv_preemptions_total": cur_p,
                    "aborted_total": aborted_total,
                    "n": 1,
                    "timestamp": now_iso,
                }
            else:
                preempt_kpi = {
                    "value": None,
                    "unit": "/min",
                    "tag": "na",
                    "sub": f"No KV preemption counter · aborted: {aborted_total}",
                    "reason": "Engine exposes no preemption counter",
                    "aborted_total": aborted_total,
                    "n": 0,
                    "timestamp": now_iso,
                }

            kv_ratio = eng.get("kv_cache_usage_ratio")
            if kv_ratio is not None:
                kv_kpi: dict[str, Any] = {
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
                    "sub": f"Not emitted by build (max seq {ntm})" if ntm is not None else "Not emitted by engine",
                    "reason": "Engine does not emit kv_cache_usage_ratio",
                    "n": 0,
                    "timestamp": now_iso,
                }

        else:
            rstate["preemption_base"] = None
            rstate["preemption_base_ts"] = None
            queue_kpi = {"value": None, "unit": "ms", "tag": "na", "sub": "Engine offline", "reason": "Engine offline", "n": 0, "timestamp": now_iso}
            batch_kpi = {"value": None, "unit": "slots", "tag": "na", "sub": "Engine offline", "reason": "Engine offline", "n": 0, "timestamp": now_iso}
            preempt_kpi = {
                "value": None,
                "unit": "/min",
                "tag": "na",
                "sub": f"Engine offline · aborted: {aborted_total}",
                "reason": "Engine offline",
                "aborted_total": aborted_total,
                "n": 0,
                "timestamp": now_iso,
            }
            kv_kpi = {"value": None, "unit": "%", "tag": "na", "sub": "Engine offline", "reason": "Engine offline", "n": 0, "timestamp": now_iso}

        # PCIe utilization comes directly from live NVML TX/RX even when /metrics scraper is offline (e.g. Ollama)
        ptx = hw.get("pcie_tx_mbs")
        prx = hw.get("pcie_rx_mbs")
        if ptx is not None or prx is not None:
            pcie_total_mbs = round((ptx or 0.0) + (prx or 0.0), 2)
            pcie_kpi = {
                "value": round(min(100.0, (pcie_total_mbs / (PCIE_MEASURED_PROBE_GBS * 1024.0)) * 100.0), 2),
                "unit": "%",
                "tag": "live",
                "sub": f"{pcie_total_mbs:.1f} MB/s / {PCIE_MEASURED_PROBE_GBS} GB/s",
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

        live_pre = eng.get("prefill_tps") if eng_online else None
        live_dec = eng.get("decode_tps") if eng_online else None
        eff_pre = live_pre if live_pre is not None else summary["prefill_tps"]
        eff_dec = live_dec if live_dec is not None else summary["decode_tps"]

        if summary["prefix_cache_hit_pct"] is not None:
            prefix_kpi: dict[str, Any] = {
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
                **({"reason": "No prompts processed yet"} if denom == 0 else {}),
            }
        else:
            prefix_kpi = {
                "value": None,
                "unit": "%",
                "tag": "na",
                "sub": "No cache_n data in scope",
                "reason": "No cache_n data in scope",
                "n": 0,
                "timestamp": scope_ts,
            }

        if summary["spec_accept_pct"] is not None:
            spec_kpi: dict[str, Any] = {
                "value": summary["spec_accept_pct"],
                "unit": "%",
                "tag": hist_tag,
                "sub": "Scoped run drafts",
                "n": n_turns,
                "timestamp": scope_ts,
            }
        elif eng_online and eng.get("spec_decode_draft_tokens_total"):
            dt = int(eng["spec_decode_draft_tokens_total"])
            da = int(eng.get("spec_decode_accepted_tokens_total") or 0)
            spec_kpi = {
                "value": round((da / dt) * 100.0, 1),
                "unit": "%",
                "tag": "live",
                "sub": f"{da}/{dt} drafts",
                "n": dt,
                "timestamp": now_iso,
            }
        else:
            spec_kpi = {
                "value": None,
                "unit": "%",
                "tag": "na",
                "sub": "No drafter active",
                "reason": "No speculative draft tokens",
                "n": 0,
                "timestamp": now_iso,
            }

        eng_cfg = _get_engine_config()
        latest_turn_model = next(
            (str(t["model"]) for t in reversed(turns) if isinstance(t, dict) and t.get("model")),
            None,
        )
        active_model = fp.get("model") or latest_turn_model or eng_cfg.get("model") or backend_info.get("model")
        active_quant = fp.get("quant") or eng_cfg.get("quant")
        quant_loss = read_baseline_quant_loss(
            _get_baselines_path(), active_model=active_model, active_quant=active_quant
        )
        quant_kpi: dict[str, Any] = {
            "value": quant_loss["value"],
            "unit": "pp",
            "tag": quant_loss["tag"],
            "sub": quant_loss["sub"],
            "baseline_quant": quant_loss["baseline_quant"],
            "n": quant_loss["n"],
            "timestamp": now_iso,
            **({"reason": quant_loss["sub"]} if quant_loss["value"] is None else {}),
        }

        profile_name, rprof = _roofline_profile_for_model(active_model)
        if rprof is None:
            no_prof_reason = (
                f"No roofline profile for model '{active_model}'"
                if active_model
                else "No active model reported"
            )
            mem_bw_kpi: dict[str, Any] = {
                "value": None,
                "unit": "%",
                "tag": "na",
                "sub": no_prof_reason,
                "reason": no_prof_reason,
                "gpu_bw_pct": None,
                "gpu_est_gbs": None,
                "gpu_peak_gbs": GPU_PEAK_MEM_BW_GBS,
                "ram_bw_pct": None,
                "ram_est_gbs": None,
                "ram_peak_gbs": SYS_RAM_PEAK_BW_GBS,
                "nvml_mem_ctrl_pct": hw.get("mem_ctrl_util_pct") if eng_online else None,
                "n": n_turns,
                "timestamp": scope_ts,
            }
            ai_kpi: dict[str, Any] = {
                "value": None,
                "unit": "FLOP/B",
                "tag": "na",
                "sub": no_prof_reason,
                "reason": no_prof_reason,
                "formula": None,
                "model_profile": None,
                "dense_peak_fp16_tflops": GPU_DENSE_FP16_TC_TFLOPS,
                "dense_peak_fp32_tflops": GPU_DENSE_FP32_TFLOPS,
                "peak_bw_gbs": GPU_PEAK_MEM_BW_GBS,
                "ridge_point_flop_b": GPU_RIDGE_POINT_FLOP_B,
                "n": 0,
                "timestamp": now_iso,
            }
        else:
            gpu_bw_gbs = ram_bw_gbs = gpu_bw_pct = ram_bw_pct = None
            if eff_dec and eff_dec > 0:
                gpu_bw_gbs = round(float(eff_dec) * rprof["gpu_bytes_per_tok_gb"], 2)
                ram_bw_gbs = round(float(eff_dec) * rprof["ram_bytes_per_tok_gb"], 2)
                gpu_bw_pct = round(min(100.0, (gpu_bw_gbs / GPU_PEAK_MEM_BW_GBS) * 100.0), 1)
                ram_bw_pct = round(min(100.0, (ram_bw_gbs / SYS_RAM_PEAK_BW_GBS) * 100.0), 1) if rprof["ram_bytes_per_tok_gb"] > 0 else 0.0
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
                "nvml_mem_ctrl_pct": hw.get("mem_ctrl_util_pct") if eng_online else None,
                "n": n_turns,
                "timestamp": scope_ts,
                **({"reason": "No decode throughput in scope"} if gpu_bw_pct is None else {}),
            }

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

        tok_per_j = summary["tokens_per_joule"]
        cost_1m = summary["cost_per_1m_usd"]
        e_turns = summary["energy_turns"]
        e_tag = ("measured" if eng_online else "stale") if tok_per_j is not None else "na"
        cpu_info = (
            {
                "cpu_power_status": hw["cpu_power_status"],
                "cpu_power_source": hw.get("cpu_power_source"),
                "cpu_power_reason": hw.get("cpu_power_reason"),
            }
            if hw.get("cpu_power_status") in ("available", "blocked")
            else (
                store.cpu_energy_status()
                if hasattr(store, "cpu_energy_status")
                else {"cpu_power_status": "unavailable", "cpu_power_source": None, "cpu_power_reason": "CPU energy sensor unavailable"}
            )
        )

        # Contract Section 5.4 top-level fields from deps.get_backend_info() & deps.get_config_hash()
        cfg_hash = deps.get_config_hash()
        if cfg_hash is None:
            cfg_hash = backend_info.get("config_hash")
        ctx_limit = backend_info.get("context_limit")
        ctx_source = backend_info.get("context_limit_source") or "unknown"
        ctx_reason = backend_info.get("reason") or (
            "Context limit unknown for active backend" if ctx_limit is None else None
        )

        result: dict[str, Any] = {
            "config_hash": cfg_hash,
            "backend_type": backend_info.get("backend_type") or "unknown",
            "model_name": active_model,
            "context_limit": ctx_limit,
            "context_limit_display": ctx_limit if ctx_limit is not None else "N/A",
            "context_limit_source": ctx_source,
            "engine_alive": engine_alive,
            "count_method": backend_info.get("count_method") or "unknown",
            "slo_profile": profile_key,
            "slo_ttft_ms": slo_ttft,
            "slo_itl_ms": slo_itl,
            "cost_per_kwh": kwh_rate,
            "sample_runs": n_turns,
            "engine_online": eng_online,
            "gpu_energy_j": summary["gpu_energy_j"],
            "cpu_energy_j": summary["cpu_energy_j"],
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
            "offload": _build_offload_snapshot(
                hw, eng, active_engine=active_backend_type, engine_config=eng_cfg, engine_online=eng_online
            ),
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
                    **({"reason": "No eligible turns in scope"} if slo_pct is None else {}),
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
                    **({"reason": "No turns with ttft_ms in scope"} if ttft_b["p99"] is None else {}),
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
                    **({"reason": "No turns with ITL samples in scope"} if itl_b["p99"] is None else {}),
                },
                "queueing_delay_ms": queue_kpi,
                "prefill_tps": {
                    "value": round(float(eff_pre), 1) if eff_pre is not None else None,
                    "unit": "tok/s",
                    "tag": "live" if live_pre is not None else (hist_tag if eff_pre is not None else "na"),
                    "sub": "Live /metrics" if live_pre is not None else (f"{'Weighted run' if not is_legacy else 'Legacy run'} (n={n_turns})" if eff_pre is not None else "No prefill throughput"),
                    "n": 1 if live_pre is not None else n_turns,
                    "timestamp": now_iso if live_pre is not None else scope_ts,
                    **({"reason": "No prefill throughput in scope"} if eff_pre is None else {}),
                },
                "decode_tps": {
                    "value": round(float(eff_dec), 1) if eff_dec is not None else None,
                    "unit": "tok/s",
                    "tag": "live" if live_dec is not None else (hist_tag if eff_dec is not None else "na"),
                    "sub": "Live /metrics" if live_dec is not None else (f"{'Weighted run' if not is_legacy else 'Legacy run'} (n={n_turns})" if eff_dec is not None else "No decode throughput"),
                    "n": 1 if live_dec is not None else n_turns,
                    "timestamp": now_iso if live_dec is not None else scope_ts,
                    **({"reason": "No decode throughput in scope"} if eff_dec is None else {}),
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
                    "sub": f"GPU only · ${kwh_rate:.2f}/kWh ({e_turns} turns)" if cost_1m is not None else f"GPU only · ${kwh_rate:.2f}/kWh (no energy samples)",
                    "scope": "GPU only",
                    "n": e_turns,
                    "timestamp": scope_ts,
                    **({"reason": "No integrated energy samples"} if cost_1m is None else {}),
                },
                "tokens_per_joule": {
                    "value": tok_per_j,
                    "unit": "tok/J",
                    "tag": e_tag,
                    "sub": f"GPU only · {summary['gpu_energy_j']} J across {e_turns} turns" if tok_per_j is not None else "GPU only · No integrated energy samples yet",
                    "scope": "GPU only",
                    "gpu_energy_j": summary["gpu_energy_j"],
                    "n": e_turns,
                    "timestamp": scope_ts,
                    **({"reason": "No integrated energy samples"} if tok_per_j is None else {}),
                },
            },
            "timestamp": now_iso,
        }
        if ctx_limit is None and ctx_reason:
            result["context_limit_reason"] = ctx_reason
        return result

    async def _parse_json_object(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        return body

    # ------------------------------------------------------------------
    # Read-only HTTP routes (guarded by require_read_auth on non-loopback)
    # ------------------------------------------------------------------

    @router.get("/api/kpis", dependencies=[Depends(_dep_require_read_auth)])
    async def api_kpis(
        slo: str | None = Query(default=None),
        rate: str | None = Query(default=None),
        run_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        parsed_slo = _parse_slo(slo, default=None)
        parsed_rate = _parse_rate(rate, default=None)
        safe_run_id = _validate_run_id(run_id) if run_id else None
        eng = await _safe_engine_metrics()
        return await asyncio.to_thread(
            _compute_kpis,
            slo_override=parsed_slo,
            rate_override=parsed_rate,
            run_id=safe_run_id,
            eng_snapshot=eng,
        )

    @router.get("/api/hardware", dependencies=[Depends(_dep_require_read_auth)])
    async def api_hardware() -> dict[str, Any]:
        return store.latest_hardware()

    @router.get("/api/hardware/history", dependencies=[Depends(_dep_require_read_auth)])
    async def api_hardware_history(limit: str | None = Query(default=None)) -> dict[str, Any]:
        lim = _parse_int_query(limit, default=120, min_val=1, max_val=240, name="limit")
        return {"samples": store.hardware_history(lim), "sync": store.sync_info()}

    @router.get("/api/engine/metrics", dependencies=[Depends(_dep_require_read_auth)])
    async def api_engine_metrics() -> dict[str, Any]:
        return await _safe_engine_metrics()

    @router.get("/api/offload", dependencies=[Depends(_dep_require_read_auth)])
    async def api_offload() -> dict[str, Any]:
        eng = await _safe_engine_metrics()
        backend_info = _redact_dict(deps.get_backend_info() or {}, log_prompt_content=True, redact_paths=True)
        eng_online = _resolve_engine_online(backend_info, eng, store.last_turn())
        return _build_offload_snapshot(
            store.latest_hardware(),
            eng,
            active_engine=backend_info.get("backend_type") or _get_active_engine(),
            engine_config=_get_engine_config(),
            engine_online=eng_online,
        )

    @router.get("/api/engine_config", dependencies=[Depends(_dep_require_read_auth)])
    async def get_engine_config() -> dict[str, Any]:
        return _get_engine_config()

    @router.get("/api/active_engine", dependencies=[Depends(_dep_require_read_auth)])
    async def get_active_engine() -> dict[str, Any]:
        eng = _get_active_engine()
        urls = rstate["engine_urls"]
        return {
            "engine": eng,
            "url": urls.get(eng),
            "engines": dict(urls),
        }

    @router.get("/api/sync_rate", dependencies=[Depends(_dep_require_read_auth)])
    async def get_sync_rate() -> dict[str, Any]:
        return store.sync_info()

    @router.get("/api/runs", dependencies=[Depends(_dep_require_read_auth)])
    async def api_runs() -> dict[str, Any]:
        items = await asyncio.to_thread(_list_runs_with_turns, _get_runs_dir())
        slo_prof = _get_slo_profile()
        kwh = _get_cost_per_kwh()
        compact = []
        for r in items:
            existing_summary = r.get("summary")
            if isinstance(existing_summary, dict) and "slo_breakdown" in existing_summary:
                summary = existing_summary
            else:
                summary = summarize_run_turns(
                    r.get("turns") or [],
                    slo_profile=slo_prof,
                    cost_per_kwh=kwh,
                    wall_window_s=r.get("wall_window_s"),
                )
            compact.append({
                "run_id": r.get("run_id"),
                "label": r.get("label"),
                "status": r.get("status"),
                "started_at": r.get("started_at"),
                "finished_at": r.get("finished_at"),
                "n_turns": len(r.get("turns") or []),
                "fingerprint": _redact_dict(r.get("fingerprint") or {}, log_prompt_content=True, redact_paths=True),
                "summary": summary,
                "slo_breakdown": summary.get("slo_breakdown"),
                "error": _sanitize_string(str(r["error"]), redact_paths=True) if r.get("error") else None,
            })
        return {"runs": compact, "active_run_id": _get_active_run_id()}

    @router.get("/api/runs/{run_id}", dependencies=[Depends(_dep_require_read_auth)])
    async def api_run_detail(run_id: str) -> dict[str, Any]:
        safe_id = _validate_run_id(run_id)
        rec = await asyncio.to_thread(_load_run_with_turns, _get_runs_dir(), safe_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run '{safe_id}' not found")
        return _redact_dict(rec, log_prompt_content=deps.log_prompt_content, redact_paths=True)

    @router.get("/api/compare", dependencies=[Depends(_dep_require_read_auth)])
    async def api_compare(a: str | None = Query(default=None), b: str | None = Query(default=None)) -> dict[str, Any]:
        if not a or not b:
            raise HTTPException(status_code=400, detail="Query parameters 'a' and 'b' are required")
        safe_a = _validate_run_id(a)
        safe_b = _validate_run_id(b)
        runs_dir = _get_runs_dir()
        ra = await asyncio.to_thread(_load_run_with_turns, runs_dir, safe_a)
        rb = await asyncio.to_thread(_load_run_with_turns, runs_dir, safe_b)
        if ra is None or rb is None:
            raise HTTPException(status_code=404, detail="One or both run IDs not found")
        slo_prof = _get_slo_profile()
        kwh = _get_cost_per_kwh()
        if ra.get("summary") is None:
            ra["summary"] = summarize_run_turns(ra.get("turns") or [], slo_profile=slo_prof, cost_per_kwh=kwh, wall_window_s=ra.get("wall_window_s"))
        if rb.get("summary") is None:
            rb["summary"] = summarize_run_turns(rb.get("turns") or [], slo_profile=slo_prof, cost_per_kwh=kwh, wall_window_s=rb.get("wall_window_s"))
        return compare_run_summaries(ra, rb)

    @router.get("/api/recent_runs", dependencies=[Depends(_dep_require_read_auth)])
    async def api_recent_runs(limit: str | None = Query(default=None)) -> dict[str, Any]:
        lim = _parse_int_query(limit, default=50, min_val=1, max_val=500, name="limit")
        runs = await asyncio.to_thread(_get_recent_runs, lim)
        lt = store.last_turn()
        return {
            "runs": runs,
            "last_turn": _redact_dict(lt, log_prompt_content=deps.log_prompt_content) if isinstance(lt, dict) else None,
        }

    @router.get("/api/events", dependencies=[Depends(_dep_require_read_auth)])
    async def api_events(request: Request) -> StreamingResponse:
        if hasattr(store, "add_subscriber") and hasattr(store, "remove_subscriber"):
            q = store.add_subscriber()
            remove_sub = store.remove_subscriber
        else:
            q = rstate["pubsub"].add_subscriber()
            remove_sub = rstate["pubsub"].remove_subscriber

        async def _event_stream() -> AsyncIterator[str]:
            try:
                lt = store.last_turn()
                init_payload = {
                    "type": "connected",
                    "engine": _get_active_engine(),
                    "last_turn": _redact_dict(lt, log_prompt_content=deps.log_prompt_content) if isinstance(lt, dict) else None,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                yield f"data: {json.dumps(init_payload, separators=(',', ':'))}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=15.0)
                        safe = _redact_dict(event, log_prompt_content=deps.log_prompt_content)
                        yield f"data: {json.dumps(safe, separators=(',', ':'))}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                remove_sub(q)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # State-changing POST routes (ALL require gateway token everywhere)
    # ------------------------------------------------------------------

    @router.post("/api/sync_rate", dependencies=[Depends(_dep_require_auth)])
    async def set_sync_rate(request: Request) -> dict[str, Any]:
        body = await _parse_json_object(request)
        mode = body.get("mode", body.get("hz", "auto"))
        try:
            info = store.set_sync_mode(str(mode))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _publish({"type": "sync_rate", "data": info})
        return info

    @router.post("/api/active_engine", dependencies=[Depends(_dep_require_auth)])
    async def set_active_engine(request: Request) -> dict[str, Any]:
        body = await _parse_json_object(request)
        try:
            eng = _normalize_engine(body.get("engine"), default=_get_active_engine())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _set_active_engine(eng)
        _publish({
            "type": "engine_switched",
            "engine": eng,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return {"engine": eng, "url": rstate["engine_urls"].get(eng)}

    @router.post("/api/engine_config", dependencies=[Depends(_dep_require_auth)])
    async def set_engine_config(request: Request) -> dict[str, Any]:
        body = await _parse_json_object(request)
        return _set_engine_config(body)

    @router.post("/api/runs/start", dependencies=[Depends(_dep_require_auth)])
    async def api_runs_start(request: Request) -> dict[str, Any]:
        body = await _parse_json_object(request)
        label = str(body.get("label") or body.get("engine") or "run")
        engine = str(body.get("engine") or _get_active_engine())
        run_id = make_run_id(engine, label)
        hw = store.latest_hardware()
        fingerprint = _redact_dict(
            {
                "engine": engine,
                "build": body.get("build", ""),
                "model": body.get("model", ""),
                "quant": body.get("quant", ""),
                "kv": body.get("kv", ""),
                "ctx": body.get("ctx"),
                "flags": body.get("flags", {}),
                "flags_raw": body.get("flags_raw", ""),
                "config_hash": deps.get_config_hash(),
                "hardware": body.get("hardware") or {
                    "gpu": hw.get("gpu_name"),
                    "driver": hw.get("driver_version"),
                    "vram_total_mb": hw.get("vram_total_mb"),
                    "ram_total_gb": hw.get("ram_total_gb"),
                    "gpu_dense_fp16_tflops": GPU_DENSE_FP16_TC_TFLOPS,
                    "gpu_peak_bw_gbs": GPU_PEAK_MEM_BW_GBS,
                    "sys_ram_peak_bw_gbs": SYS_RAM_PEAK_BW_GBS,
                },
            },
            log_prompt_content=True,
            redact_paths=True,
        )
        record = {
            "run_id": run_id,
            "label": label,
            "status": "running",
            "notes": _sanitize_string(str(body.get("notes", "")), redact_paths=True),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "started_mono": time.monotonic(),
            "finished_at": None,
            "wall_window_s": None,
            "fingerprint": fingerprint,
            "turns": [],
            "summary": None,
        }
        await asyncio.to_thread(save_run_record, _get_runs_dir(), record)
        if body.get("activate", True):
            _set_active_run_id(run_id)
            _set_engine_config({
                **_get_engine_config(),
                "model": fingerprint.get("model"),
                "quant": fingerprint.get("quant"),
                "kv": fingerprint.get("kv"),
                "ctx": fingerprint.get("ctx"),
                "build": fingerprint.get("build"),
                "flags_raw": fingerprint.get("flags_raw"),
                **(fingerprint["flags"] if isinstance(fingerprint.get("flags"), dict) else {}),
            })
        return {"run_id": run_id, "record": record}

    @router.post("/api/runs/{run_id}/finish", dependencies=[Depends(_dep_require_auth)])
    async def api_runs_finish(run_id: str, request: Request) -> dict[str, Any]:
        safe_id = _validate_run_id(run_id)
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")
        runs_dir = _get_runs_dir()
        with rstate["runs_lock"]:
            rec = _load_run_with_turns(runs_dir, safe_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Run '{safe_id}' not found")
            status = str(body.get("status", "finished"))
            wall_s = body.get("wall_window_s")
            if wall_s is None and rec.get("started_mono") is not None:
                wall_s = round(max(0.001, time.monotonic() - float(rec["started_mono"])), 3)
            rec["status"] = status
            rec["finished_at"] = datetime.now(timezone.utc).isoformat()
            rec["wall_window_s"] = wall_s
            if body.get("error"):
                rec["error"] = _sanitize_string(str(body["error"]), redact_paths=True)
            if body.get("notes"):
                rec["notes"] = _sanitize_string(str(body["notes"]), redact_paths=True)
            rec["summary"] = summarize_run_turns(
                rec.get("turns") or [],
                slo_profile=_get_slo_profile(),
                cost_per_kwh=_get_cost_per_kwh(),
                wall_window_s=wall_s,
            )
            save_run_record(runs_dir, rec)
            _clear_sidecar_turns(runs_dir, safe_id)
        if _get_active_run_id() == safe_id and body.get("deactivate", False):
            _set_active_run_id(None)
        return _redact_dict(rec, log_prompt_content=deps.log_prompt_content, redact_paths=True)

    @router.post("/api/runs/{run_id}/grade", dependencies=[Depends(_dep_require_auth)])
    async def api_runs_grade(run_id: str, request: Request) -> dict[str, Any]:
        safe_id = _validate_run_id(run_id)
        body = await _parse_json_object(request)
        turn_id = body.get("turn_id")
        runs_dir = _get_runs_dir()
        with rstate["runs_lock"]:
            rec = _load_run_with_turns(runs_dir, safe_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Run '{safe_id}' not found")
            turns = rec.get("turns") or []
            target = next(
                (t for t in reversed(turns) if t.get("turn_id") == turn_id),
                turns[-1] if turns and not turn_id else None,
            )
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
                slo_profile=_get_slo_profile(),
                cost_per_kwh=_get_cost_per_kwh(),
                wall_window_s=rec.get("wall_window_s"),
            )
            save_run_record(runs_dir, rec)
            _clear_sidecar_turns(runs_dir, safe_id)
        return {"ok": True, "turn_id": target.get("turn_id"), "summary": rec["summary"]}

    # ------------------------------------------------------------------
    # WebSocket /ws/telemetry (handshake guard before accept(); mutating cmds gated)
    # ------------------------------------------------------------------

    @router.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        ok, close_code, reason = await deps.authorize_ws_handshake(ws)
        if not ok:
            await ws.close(code=close_code or 4401, reason=(reason or "Unauthorized")[:120])
            return

        if hasattr(store, "set_event_loop"):
            with contextlib.suppress(RuntimeError):
                store.set_event_loop(asyncio.get_running_loop())

        await ws.accept()

        # Recognize a valid header token if already passed at handshake (never from query strings).
        hdr_auth = ws.headers.get("authorization")
        hdr_key = ws.headers.get("x-api-key")
        hdr_tok: str | None = None
        if hdr_auth:
            parts = hdr_auth.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                hdr_tok = parts[1].strip()
        elif hdr_key and hdr_key.strip():
            hdr_tok = hdr_key.strip()
        ws_authed = bool(hdr_tok and deps.verify_ws_token(hdr_tok))
        added_ws = False
        remove_ws = store.remove_ws if (hasattr(store, "add_ws") and hasattr(store, "remove_ws")) else rstate["pubsub"].remove_ws

        try:
            eng = await _safe_engine_metrics()
            lt = store.last_turn()
            init_msg = {
                "type": "init",
                "hw": store.latest_hardware(),
                "engine": eng,
                "kpis": await asyncio.to_thread(_compute_kpis, eng_snapshot=eng),
                "sync": store.sync_info(),
                "last_turn": _redact_dict(lt, log_prompt_content=deps.log_prompt_content) if isinstance(lt, dict) else None,
            }
            await ws.send_text(json.dumps(init_msg, separators=(",", ":")))
            if hasattr(store, "add_ws") and hasattr(store, "remove_ws"):
                store.add_ws(ws)
            else:
                rstate["pubsub"].add_ws(ws)
            added_ws = True

            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                cmd = msg.get("cmd")
                if cmd == "ping":
                    await ws.send_text(json.dumps({
                        "type": "pong",
                        "t": msg.get("t"),
                        "srv_us": store.latest_hardware().get("sample_us"),
                        "hz": store.sync_info().get("effective_hz"),
                    }, separators=(",", ":")))
                elif cmd == "auth":
                    provided = msg.get("token")
                    if isinstance(provided, str) and deps.verify_ws_token(provided):
                        ws_authed = True
                        await ws.send_text(json.dumps({"type": "auth_ok"}, separators=(",", ":")))
                    else:
                        ws_authed = False
                        await ws.send_text(json.dumps({
                            "type": "error",
                            "code": "unauthorized",
                            "cmd": "auth",
                            "message": "Invalid gateway token",
                        }, separators=(",", ":")))
                elif cmd in ("set_hz", "set_engine", "set_slo", "set_rate"):
                    if not ws_authed:
                        await ws.send_text(json.dumps({
                            "type": "error",
                            "code": "unauthorized",
                            "cmd": cmd,
                            "message": "Authentication required for mutating WebSocket commands",
                        }, separators=(",", ":")))
                        continue
                    if cmd == "set_hz":
                        try:
                            info = store.set_sync_mode(str(msg.get("mode", msg.get("hz", "auto"))))
                        except (ValueError, HTTPException) as exc:
                            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                            await ws.send_text(json.dumps({
                                "type": "error",
                                "code": "invalid_request",
                                "cmd": cmd,
                                "message": str(detail),
                            }, separators=(",", ":")))
                            continue
                        _publish({"type": "sync_rate", "data": info})
                    elif cmd == "set_engine":
                        try:
                            eng_name = _normalize_engine(msg.get("engine"), default=_get_active_engine())
                        except ValueError as exc:
                            await ws.send_text(json.dumps({
                                "type": "error",
                                "code": "invalid_request",
                                "cmd": cmd,
                                "message": str(exc),
                            }, separators=(",", ":")))
                            continue
                        _set_active_engine(eng_name)
                        _publish({"type": "engine_switched", "engine": eng_name})
                    elif cmd == "set_slo":
                        slo_val = str(msg.get("slo", ""))
                        if slo_val not in SLO_PROFILES:
                            await ws.send_text(json.dumps({
                                "type": "error",
                                "code": "invalid_request",
                                "cmd": cmd,
                                "message": f"Invalid slo profile '{slo_val}'",
                            }, separators=(",", ":")))
                            continue
                        _set_slo_profile(slo_val)
                        eng_snap = await _safe_engine_metrics()
                        kpis = await asyncio.to_thread(_compute_kpis, eng_snapshot=eng_snap)
                        await _broadcast_ws({"type": "kpis", "data": kpis})
                    elif cmd == "set_rate":
                        try:
                            rate_val = float(msg.get("rate"))
                            if not math.isfinite(rate_val) or rate_val < 0.0 or rate_val > 5.0:
                                raise ValueError("rate out of range")
                        except (TypeError, ValueError):
                            await ws.send_text(json.dumps({
                                "type": "error",
                                "code": "invalid_request",
                                "cmd": cmd,
                                "message": "Invalid rate; expected number between 0.0 and 5.0",
                            }, separators=(",", ":")))
                            continue
                        _set_cost_per_kwh(rate_val)
                        eng_snap = await _safe_engine_metrics()
                        kpis = await asyncio.to_thread(_compute_kpis, eng_snapshot=eng_snap)
                        await _broadcast_ws({"type": "kpis", "data": kpis})
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            if added_ws:
                remove_ws(ws)

    return router
