#!/usr/bin/env python3
"""Read-only preflight safety gate (P5) and engine pin verifier (P15) for LeanLLM-6GB.

Refuses unsafe llama-server / Strata starts with a non-zero exit code (2) and clear
human-readable and JSON diagnostics. NEVER modifies Windows settings, pagefile, files,
or running processes.

Usage:
    python scripts/preflight.py --print-status
    python scripts/preflight.py --json
    python scripts/preflight.py --profile qwen4_35b_mmap --min-commit-headroom-gb 6.0
    python scripts/preflight.py --verify-pin-only --json
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PIN_PATH = REPO_ROOT / "configs" / "engine_pin.json"
DEFAULT_PORTS = (8080, 8095)
INFO_PORTS = (8787,)
STRAY_PROCESS_NAMES = ("llama-server.exe", "llama-server", "strata.exe", "strata")

EXIT_PASS = 0
EXIT_ERROR = 1
EXIT_REFUSED = 2

_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_GIB = 1024 ** 3
_MIB = 1024 ** 2

DEFAULT_PROFILE_PATHS: dict[str, tuple[list[str], list[str]]] = {
    "qwen4_35b_mmap": (
        [
            r"D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
            r"D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf",
        ],
        [
            r"D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
        ],
    ),
    "qwen3_0_6b": (
        [r"D:\models\qwen3-0.6b\Qwen3-0.6B-Q4_K_M.gguf"],
        [],
    ),
    "strata_q4_lite": (
        [
            r"D:\engines\strata\q4-lite\strata.exe",
            r"D:\models\qwen4-uncensored\trunk40-AD-IQ4_XS.gguf",
            r"D:\models\qwen4-uncensored\Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf",
            r"D:\models\qwen4-uncensored\expert-profile-40x256.bin",
            r"D:\models\qwen4-uncensored\strata-pack\dense.bin",
            r"D:\models\qwen4-uncensored\strata-config-mmap.json",
        ],
        [],
    ),
}


@dataclass
class PreflightThresholds:
    min_c_free_gb: float = 10.0
    warn_c_free_gb: float = 15.0
    min_d_free_gb: float = 10.0
    warn_d_free_gb: float = 20.0
    min_commit_headroom_gb: float = 6.0
    warn_commit_headroom_gb: float = 9.0
    max_commit_pct: float = 82.0
    warn_commit_pct: float = 75.0
    min_ram_avail_gb: float = 8.0
    warn_ram_avail_gb: float = 10.0
    min_vram_free_mb: float = 4600.0
    warn_vram_free_mb: float = 5000.0
    max_gpu_temp_c: float = 88.0
    warn_gpu_temp_c: float = 80.0
    require_d_drive: bool = True


PROFILE_THRESHOLDS: dict[str, PreflightThresholds] = {
    "qwen4_35b_mmap": PreflightThresholds(),
    "strata_q4_lite": PreflightThresholds(),
    "qwen3_0_6b": PreflightThresholds(
        min_c_free_gb=8.0,
        warn_c_free_gb=12.0,
        min_d_free_gb=5.0,
        warn_d_free_gb=10.0,
        min_commit_headroom_gb=2.0,
        warn_commit_headroom_gb=4.0,
        max_commit_pct=90.0,
        warn_commit_pct=80.0,
        min_ram_avail_gb=3.0,
        warn_ram_avail_gb=5.0,
        min_vram_free_mb=1500.0,
        warn_vram_free_mb=2000.0,
    ),
}


@dataclass
class PreflightDeps:
    disk_fn: Callable[[str], dict[str, Any] | None] | None = None
    memory_fn: Callable[[], dict[str, Any]] | None = None
    gpu_fn: Callable[[], dict[str, Any] | None] | None = None
    processes_fn: Callable[[], list[dict[str, Any]]] | None = None
    ports_fn: Callable[[tuple[int, ...]], list[dict[str, Any]]] | None = None
    file_stat_fn: Callable[[str], int | None] | None = None
    hash_fn: Callable[[Path], str] | None = None
    run_version_fn: Callable[[str], tuple[int, str]] | None = None
    require_d_check_fn: Callable[[str], bool] | None = None


@dataclass
class _WinPerfInfo:
    available: bool
    error: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "NOT SUPPORTED", "NONE"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file strictly read-only."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run_engine_version(executable: str, timeout_s: float = 10.0) -> tuple[int, str]:
    """Run `<executable> --version` read-only and return (exit_code, combined_output)."""
    proc = subprocess.run(
        [executable, "--version"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    combined = "\n".join(part.strip() for part in (proc.stdout, proc.stderr) if part and part.strip())
    return proc.returncode, combined


def _read_disk(drive_root: str) -> dict[str, Any] | None:
    target = drive_root
    if len(target) == 2 and target[1] == ":":
        target = target + "\\"
    try:
        usage = psutil.disk_usage(target)
        return {
            "drive": target.rstrip("\\"),
            "total_gb": round(usage.total / _GIB, 2),
            "used_gb": round(usage.used / _GIB, 2),
            "free_gb": round(usage.free / _GIB, 2),
            "used_pct": round(float(usage.percent), 1),
        }
    except OSError:
        return None


def _read_win32_performance_info() -> _WinPerfInfo:
    if sys.platform != "win32":
        return _WinPerfInfo(available=False, error="not_windows")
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
            return _WinPerfInfo(available=False, error="GetPerformanceInfo returned FALSE")
        page = int(pi.PageSize)
        commit_used = (pi.CommitTotal * page) / _GIB
        commit_limit = (pi.CommitLimit * page) / _GIB
        commit_peak = (pi.CommitPeak * page) / _GIB
        commit_headroom = max(0.0, commit_limit - commit_used)
        commit_pct = (commit_used / commit_limit * 100.0) if commit_limit > 0 else None
        return _WinPerfInfo(
            available=True,
            data={
                "commit_used_gb": round(commit_used, 2),
                "commit_limit_gb": round(commit_limit, 2),
                "commit_headroom_gb": round(commit_headroom, 2),
                "commit_peak_gb": round(commit_peak, 2),
                "commit_pct": round(commit_pct, 1) if commit_pct is not None else None,
                "physical_total_gb": round((pi.PhysicalTotal * page) / _GIB, 2),
                "physical_avail_gb": round((pi.PhysicalAvailable * page) / _GIB, 2),
                "sys_cache_gb": round((pi.SystemCache * page) / _GIB, 2),
                "kernel_paged_mb": round((pi.KernelPaged * page) / _MIB, 1),
                "kernel_nonpaged_mb": round((pi.KernelNonpaged * page) / _MIB, 1),
                "page_size_bytes": page,
                "process_count": int(pi.ProcessCount),
                "thread_count": int(pi.ThreadCount),
            },
        )
    except Exception as exc:
        return _WinPerfInfo(available=False, error=f"{type(exc).__name__}: {exc}")


def read_memory_status() -> dict[str, Any]:
    """Read Windows commit charge (GetPerformanceInfo) plus psutil RAM & swap."""
    vm = psutil.virtual_memory()
    try:
        swap = psutil.swap_memory()
        swap_total_gb = round(swap.total / _GIB, 2)
        swap_used_gb = round(swap.used / _GIB, 2)
        swap_free_gb = round(swap.free / _GIB, 2)
        swap_used_pct = round(float(swap.percent), 1)
    except Exception:
        swap_total_gb = None
        swap_used_gb = None
        swap_free_gb = None
        swap_used_pct = None
    win = _read_win32_performance_info()

    result: dict[str, Any] = {
        "ram_total_gb": round(vm.total / _GIB, 2),
        "ram_used_gb": round(vm.used / _GIB, 2),
        "ram_avail_gb": round(vm.available / _GIB, 2),
        "ram_used_pct": round(float(vm.percent), 1),
        "swap_total_gb": swap_total_gb,
        "swap_used_gb": swap_used_gb,
        "swap_free_gb": swap_free_gb,
        "swap_used_pct": swap_used_pct,
        "win32_perf_available": win.available,
        "win32_perf_error": win.error,
        "commit_used_gb": None,
        "commit_limit_gb": None,
        "commit_headroom_gb": None,
        "commit_peak_gb": None,
        "commit_pct": None,
        "sys_cache_gb": None,
        "kernel_paged_mb": None,
        "kernel_nonpaged_mb": None,
    }
    if win.available:
        result.update(win.data)
    return result


def _read_gpu_pynvml() -> dict[str, Any] | None:
    pynvml = None
    initialized = False
    try:
        import pynvml as _pynvml  # type: ignore[import-untyped]

        pynvml = _pynvml
        pynvml.nvmlInit()
        initialized = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp_c = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))

        power_w: float | None = None
        try:
            power_w = round(float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0, 2)
        except Exception:
            power_w = None

        power_limit_w: float | None = None
        try:
            power_limit_w = round(float(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle)) / 1000.0, 1)
        except Exception:
            power_limit_w = None

        total_mb = round(mem.total / _MIB, 1)
        used_mb = round(mem.used / _MIB, 1)
        free_mb = round(mem.free / _MIB, 1)
        return {
            "gpu_name": gpu_name,
            "vram_total_mb": total_mb,
            "vram_used_mb": used_mb,
            "vram_free_mb": free_mb,
            "gpu_util_pct": int(util.gpu),
            "gpu_temp_c": round(temp_c, 1),
            "gpu_power_w": power_w,
            "gpu_power_limit_w": power_limit_w,
            "gpu_source": "pynvml",
        }
    except Exception:
        return None
    finally:
        if initialized and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _read_gpu_nvidia_smi() -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,power.draw,power.limit,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 8:
            return None
        total_mb = _parse_float(parts[1])
        used_mb = _parse_float(parts[2])
        free_mb = _parse_float(parts[3])
        if total_mb is None or used_mb is None or free_mb is None:
            return None
        return {
            "gpu_name": parts[0],
            "vram_total_mb": round(total_mb, 1),
            "vram_used_mb": round(used_mb, 1),
            "vram_free_mb": round(free_mb, 1),
            "gpu_temp_c": _parse_float(parts[4]),
            "gpu_power_w": _parse_float(parts[5]),
            "gpu_power_limit_w": _parse_float(parts[6]),
            "gpu_util_pct": _parse_float(parts[7]),
            "gpu_source": "nvidia-smi",
        }
    except Exception:
        return None


def read_gpu_status() -> dict[str, Any] | None:
    """Read GPU VRAM, temperature, power, and utilization via pynvml or nvidia-smi."""
    return _read_gpu_pynvml() or _read_gpu_nvidia_smi()


def find_stray_processes() -> list[dict[str, Any]]:
    """Return any running llama-server or strata processes."""
    found: list[dict[str, Any]] = []
    targets = set(STRAY_PROCESS_NAMES)
    for proc in psutil.process_iter(["pid", "name", "exe", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").strip().lower()
            exe_path = proc.info.get("exe") or ""
            exe_name = os.path.basename(exe_path).lower() if exe_path else ""
            if name in targets or exe_name in targets:
                mem = proc.info.get("memory_info")
                rss_mb = round(mem.rss / _MIB, 1) if mem is not None else None
                found.append(
                    {
                        "pid": int(proc.info["pid"]),
                        "name": proc.info.get("name") or exe_name,
                        "exe": exe_path or None,
                        "rss_mb": rss_mb,
                    }
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return sorted(found, key=lambda item: item["pid"])


def _tcp_probe_open(port: int, timeout_s: float = 0.25) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        sock = None
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(timeout_s)
            if sock.connect_ex((host, port)) == 0:
                return True
        except OSError:
            continue
        finally:
            if sock is not None:
                sock.close()
    return False


def find_occupied_ports(ports: tuple[int, ...]) -> list[dict[str, Any]]:
    """Return listening TCP ports among `ports`, with owning PID/name when accessible."""
    wanted = set(int(p) for p in ports)
    occupied: dict[int, dict[str, Any]] = {}
    used_fallback = False

    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.status != psutil.CONN_LISTEN or not conn.laddr:
                continue
            port = int(conn.laddr.port)
            if port not in wanted or port in occupied:
                continue
            pid = int(conn.pid) if conn.pid else None
            proc_name = None
            if pid is not None:
                try:
                    proc_name = psutil.Process(pid).name()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    proc_name = None
            occupied[port] = {
                "port": port,
                "address": str(conn.laddr.ip),
                "pid": pid,
                "process_name": proc_name,
                "source": "psutil",
            }
    except (psutil.AccessDenied, OSError):
        used_fallback = True

    if used_fallback:
        for port in sorted(wanted):
            if port not in occupied and _tcp_probe_open(port):
                occupied[port] = {
                    "port": port,
                    "address": "loopback",
                    "pid": None,
                    "process_name": None,
                    "source": "tcp_probe",
                }
    return [occupied[p] for p in sorted(occupied)]


def _is_on_d_drive(path_str: str) -> bool:
    drive, _ = os.path.splitdrive(os.path.abspath(path_str))
    return drive.upper() == "D:"


def _default_file_stat(path_str: str) -> int | None:
    path = Path(path_str)
    if not path.exists() or not path.is_file():
        return None
    return path.stat().st_size


def verify_engine_pin(
    pin_path: str | Path = DEFAULT_PIN_PATH,
    *,
    check_version: bool = True,
    check_dlls: bool = True,
    hash_fn: Callable[[Path], str] | None = None,
    run_version_fn: Callable[[str], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Verify engine binary, pinned runtime DLL hashes, and `--version` output (P15)."""
    pin_file = Path(pin_path)
    hasher = hash_fn or compute_sha256
    version_runner = run_version_fn or run_engine_version

    if not pin_file.exists():
        return {
            "status": "fail",
            "pin_path": str(pin_file),
            "error": f"Engine pin file missing: {pin_file}",
            "files_checked": [],
            "version_check": None,
            "mismatches": [f"missing pin file: {pin_file}"],
        }

    try:
        pin = json.loads(pin_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "fail",
            "pin_path": str(pin_file),
            "error": f"Failed to read engine pin JSON: {type(exc).__name__}: {exc}",
            "files_checked": [],
            "version_check": None,
            "mismatches": [f"invalid pin JSON: {exc}"],
        }

    exe_path_str = str(pin.get("executable") or "")
    expected_version = pin.get("expected_version") or {}
    pinned_files = list(pin.get("files") or [])
    if not exe_path_str or not pinned_files:
        return {
            "status": "fail",
            "pin_path": str(pin_file),
            "error": "Engine pin JSON missing required 'executable' or 'files' entries",
            "files_checked": [],
            "version_check": None,
            "mismatches": ["incomplete pin JSON schema"],
        }

    mismatches: list[str] = []
    skipped: list[str] = []
    files_checked: list[dict[str, Any]] = []

    for entry in pinned_files:
        name = str(entry.get("name") or "")
        path_str = str(entry.get("path") or "")
        is_exe = os.path.normcase(path_str) == os.path.normcase(exe_path_str) or name.lower().endswith(".exe")
        if not is_exe and not check_dlls:
            skipped.append(f"dll_hash:{name}")
            continue
        expected_size = entry.get("size_bytes")
        expected_sha = str(entry.get("sha256") or "").strip().lower()
        target = Path(path_str)

        rec: dict[str, Any] = {
            "name": name,
            "path": path_str,
            "role": entry.get("role"),
            "expected_size_bytes": expected_size,
            "actual_size_bytes": None,
            "expected_sha256": expected_sha,
            "actual_sha256": None,
            "ok": False,
        }
        if not target.exists() or not target.is_file():
            mismatches.append(f"missing engine file: {path_str}")
            rec["error"] = "missing"
            files_checked.append(rec)
            continue

        try:
            actual_size = target.stat().st_size
            rec["actual_size_bytes"] = actual_size
            if expected_size is not None and actual_size != int(expected_size):
                mismatches.append(
                    f"size mismatch for {name}: expected {expected_size} bytes, got {actual_size}"
                )
            actual_sha = hasher(target).strip().lower()
            rec["actual_sha256"] = actual_sha
            if actual_sha != expected_sha:
                mismatches.append(
                    f"SHA-256 mismatch for {name}: expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                )
            rec["ok"] = (
                (expected_size is None or actual_size == int(expected_size))
                and actual_sha == expected_sha
            )
        except OSError as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            mismatches.append(f"failed reading {path_str}: {exc}")
        files_checked.append(rec)

    version_check: dict[str, Any] | None = None
    if check_version:
        exe_target = Path(exe_path_str)
        if not exe_target.exists():
            version_check = {"ok": False, "exit_code": None, "output": None, "error": "executable missing"}
            if not any(m.startswith(f"missing engine file: {exe_path_str}") for m in mismatches):
                mismatches.append(f"missing engine executable: {exe_path_str}")
        else:
            try:
                exit_code, output = version_runner(exe_path_str)
                expected_build = str(expected_version.get("build_number") or "")
                expected_commit = str(expected_version.get("commit") or "")
                expected_raw = str(expected_version.get("raw_line") or "")

                build_ok = bool(re.search(rf"\bbuild\s+{re.escape(expected_build)}\b", output)) if expected_build else True
                commit_ok = (expected_commit.lower() in output.lower()) if expected_commit else True
                raw_ok = (expected_raw in output) if expected_raw else True
                ok = exit_code == 0 and build_ok and commit_ok and raw_ok
                version_check = {
                    "ok": ok,
                    "exit_code": exit_code,
                    "expected_build": expected_version.get("build"),
                    "expected_commit": expected_commit,
                    "output": output,
                }
                if exit_code != 0:
                    mismatches.append(f"engine --version exited with code {exit_code}: {output}")
                elif not (build_ok and commit_ok and raw_ok):
                    mismatches.append(
                        f"engine version mismatch: expected {expected_version.get('build')} "
                        f"({expected_commit}), got {output!r}"
                    )
            except Exception as exc:
                version_check = {"ok": False, "exit_code": None, "output": None, "error": f"{type(exc).__name__}: {exc}"}
                mismatches.append(f"engine --version failed: {type(exc).__name__}: {exc}")
    else:
        skipped.append("version_check")

    return {
        "status": "pass" if not mismatches else "fail",
        "pin_path": str(pin_file),
        "engine": pin.get("engine"),
        "executable": exe_path_str,
        "expected_build": expected_version.get("build"),
        "expected_commit": expected_version.get("commit"),
        "files_checked": files_checked,
        "version_check": version_check,
        "skipped": skipped,
        "mismatches": mismatches,
        "upgrade_policy": pin.get("upgrade_policy"),
    }


def _evaluate_disk_check(
    drive: str,
    info: dict[str, Any] | None,
    min_free_gb: float,
    warn_free_gb: float,
    failures: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    if info is None:
        reason = f"Unable to inspect free disk space on {drive}"
        failures.append(reason)
        return {"status": "fail", "drive": drive, "reason": reason, "free_gb": None}
    free_gb = float(info["free_gb"])
    if free_gb < min_free_gb:
        reason = f"{drive} free disk {free_gb:.2f} GB < refuse threshold {min_free_gb:.2f} GB"
        failures.append(reason)
        return {**info, "status": "fail", "min_free_gb": min_free_gb, "warn_free_gb": warn_free_gb, "reason": reason}
    if free_gb < warn_free_gb:
        reason = f"{drive} free disk {free_gb:.2f} GB < warn threshold {warn_free_gb:.2f} GB (avoid writing logs/models to {drive})"
        warnings.append(reason)
        return {**info, "status": "warn", "min_free_gb": min_free_gb, "warn_free_gb": warn_free_gb, "reason": reason}
    return {**info, "status": "pass", "min_free_gb": min_free_gb, "warn_free_gb": warn_free_gb, "reason": None}


def run_preflight(
    *,
    profile: str = "qwen4_35b_mmap",
    thresholds: PreflightThresholds | None = None,
    ports: tuple[int, ...] = DEFAULT_PORTS,
    model_paths: list[str] | None = None,
    lora_paths: list[str] | None = None,
    pin_path: str | Path | None = DEFAULT_PIN_PATH,
    verify_pin: bool | None = None,
    check_version: bool = True,
    check_dlls: bool = True,
    deps: PreflightDeps | None = None,
) -> dict[str, Any]:
    """Run all P5 safety checks and optional P15 pin verification without modifying system state."""
    d = deps or PreflightDeps()
    th = thresholds or PreflightThresholds(**vars(PROFILE_THRESHOLDS.get(profile, PreflightThresholds())))
    if verify_pin is None:
        verify_pin = profile != "strata_q4_lite"

    disk_fn = d.disk_fn or _read_disk
    memory_fn = d.memory_fn or read_memory_status
    gpu_fn = d.gpu_fn or read_gpu_status
    processes_fn = d.processes_fn or find_stray_processes
    ports_fn = d.ports_fn or find_occupied_ports
    file_stat_fn = d.file_stat_fn or _default_file_stat
    d_drive_fn = d.require_d_check_fn or _is_on_d_drive

    failures: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    # 1. Disk checks (C: and D:)
    checks["disk_c"] = _evaluate_disk_check("C:", disk_fn("C:\\"), th.min_c_free_gb, th.warn_c_free_gb, failures, warnings)
    checks["disk_d"] = _evaluate_disk_check("D:", disk_fn("D:\\"), th.min_d_free_gb, th.warn_d_free_gb, failures, warnings)

    # 2. Windows commit charge & available RAM
    mem = memory_fn()
    mem_reasons: list[str] = []
    mem_status = "pass"
    commit_headroom = mem.get("commit_headroom_gb")
    commit_pct = mem.get("commit_pct")
    ram_avail = mem.get("ram_avail_gb")

    if commit_headroom is None or mem.get("commit_limit_gb") is None:
        mem_status = "fail"
        err = mem.get("win32_perf_error") or "Win32 GetPerformanceInfo unavailable"
        msg = f"Cannot verify Windows commit charge ({err})"
        failures.append(msg)
        mem_reasons.append(msg)
    else:
        if float(commit_headroom) < th.min_commit_headroom_gb:
            mem_status = "fail"
            msg = (
                f"Commit headroom {float(commit_headroom):.2f} GiB < refuse threshold "
                f"{th.min_commit_headroom_gb:.2f} GiB "
                f"({mem.get('commit_used_gb')}/{mem.get('commit_limit_gb')} GiB used)"
            )
            failures.append(msg)
            mem_reasons.append(msg)
        elif float(commit_headroom) < th.warn_commit_headroom_gb:
            if mem_status == "pass":
                mem_status = "warn"
            msg = (
                f"Commit headroom {float(commit_headroom):.2f} GiB < warn threshold "
                f"{th.warn_commit_headroom_gb:.2f} GiB"
            )
            warnings.append(msg)
            mem_reasons.append(msg)

        if commit_pct is not None:
            if float(commit_pct) > th.max_commit_pct:
                mem_status = "fail"
                msg = f"Commit charge {float(commit_pct):.1f}% > refuse threshold {th.max_commit_pct:.1f}%"
                failures.append(msg)
                mem_reasons.append(msg)
            elif float(commit_pct) >= th.warn_commit_pct:
                if mem_status == "pass":
                    mem_status = "warn"
                msg = f"Commit charge {float(commit_pct):.1f}% >= warn threshold {th.warn_commit_pct:.1f}%"
                warnings.append(msg)
                mem_reasons.append(msg)

    if ram_avail is None:
        mem_status = "fail"
        msg = "Available RAM could not be read"
        failures.append(msg)
        mem_reasons.append(msg)
    elif float(ram_avail) < th.min_ram_avail_gb:
        mem_status = "fail"
        msg = f"Available RAM {float(ram_avail):.2f} GiB < refuse threshold {th.min_ram_avail_gb:.2f} GiB"
        failures.append(msg)
        mem_reasons.append(msg)
    elif float(ram_avail) < th.warn_ram_avail_gb:
        if mem_status == "pass":
            mem_status = "warn"
        msg = f"Available RAM {float(ram_avail):.2f} GiB < warn threshold {th.warn_ram_avail_gb:.2f} GiB"
        warnings.append(msg)
        mem_reasons.append(msg)

    checks["memory"] = {
        **mem,
        "status": mem_status,
        "thresholds": {
            "min_commit_headroom_gb": th.min_commit_headroom_gb,
            "warn_commit_headroom_gb": th.warn_commit_headroom_gb,
            "max_commit_pct": th.max_commit_pct,
            "warn_commit_pct": th.warn_commit_pct,
            "min_ram_avail_gb": th.min_ram_avail_gb,
            "warn_ram_avail_gb": th.warn_ram_avail_gb,
        },
        "reasons": mem_reasons,
    }

    # 3. Stray engine processes
    stray = processes_fn()
    if stray:
        desc = ", ".join(f"{p['name']}(pid={p['pid']}, rss={p.get('rss_mb')}MB)" for p in stray)
        reason = f"Stray engine process(es) running: {desc}"
        failures.append(reason)
        checks["processes"] = {"status": "fail", "stray": stray, "reason": reason}
    else:
        checks["processes"] = {"status": "pass", "stray": [], "reason": None}

    # 4. Target ports (default 8080, 8095) + informational port (8787)
    occupied = ports_fn(ports)
    if occupied:
        desc = ", ".join(
            f"{p['port']}" + (f"({p.get('process_name') or 'pid'}={p['pid']})" if p.get("pid") else "")
            for p in occupied
        )
        reason = f"Target engine port(s) already occupied: {desc}"
        failures.append(reason)
        checks["ports"] = {"status": "fail", "checked": list(ports), "occupied": occupied, "reason": reason}
    else:
        checks["ports"] = {"status": "pass", "checked": list(ports), "occupied": [], "reason": None}

    bridge_ports = ports_fn(INFO_PORTS)
    telemetry_bridge = {"port": 8787, "listening": bool(bridge_ports), "details": bridge_ports}

    # 5. GPU VRAM & temperature
    gpu = gpu_fn()
    if gpu is None or gpu.get("vram_free_mb") is None:
        reason = "Unable to read GPU VRAM telemetry via pynvml or nvidia-smi"
        failures.append(reason)
        checks["gpu"] = {"status": "fail", "reason": reason, "vram_free_mb": None}
    else:
        gpu_status = "pass"
        gpu_reasons: list[str] = []
        vram_free = float(gpu["vram_free_mb"])
        temp_c = gpu.get("gpu_temp_c")
        if vram_free < th.min_vram_free_mb:
            gpu_status = "fail"
            msg = f"GPU free VRAM {vram_free:.0f} MiB < refuse threshold {th.min_vram_free_mb:.0f} MiB"
            failures.append(msg)
            gpu_reasons.append(msg)
        elif vram_free < th.warn_vram_free_mb:
            gpu_status = "warn"
            msg = f"GPU free VRAM {vram_free:.0f} MiB < warn threshold {th.warn_vram_free_mb:.0f} MiB"
            warnings.append(msg)
            gpu_reasons.append(msg)
        if temp_c is not None:
            if float(temp_c) >= th.max_gpu_temp_c:
                gpu_status = "fail"
                msg = f"GPU temperature {float(temp_c):.1f} C >= refuse threshold {th.max_gpu_temp_c:.1f} C"
                failures.append(msg)
                gpu_reasons.append(msg)
            elif float(temp_c) >= th.warn_gpu_temp_c:
                if gpu_status == "pass":
                    gpu_status = "warn"
                msg = f"GPU temperature {float(temp_c):.1f} C >= warn threshold {th.warn_gpu_temp_c:.1f} C"
                warnings.append(msg)
                gpu_reasons.append(msg)
        checks["gpu"] = {
            **gpu,
            "status": gpu_status,
            "min_vram_free_mb": th.min_vram_free_mb,
            "warn_vram_free_mb": th.warn_vram_free_mb,
            "reasons": gpu_reasons,
        }

    # 6. Model & LoRA paths on D:
    default_models, default_loras = DEFAULT_PROFILE_PATHS.get(profile, DEFAULT_PROFILE_PATHS["qwen4_35b_mmap"])
    check_models = model_paths if model_paths is not None else default_models
    check_loras = lora_paths if lora_paths is not None else default_loras
    artifact_entries: list[dict[str, Any]] = []
    artifact_failures: list[str] = []
    for kind, paths in (("model", check_models), ("lora", check_loras)):
        for p in paths:
            size_bytes = file_stat_fn(p)
            on_d = d_drive_fn(p)
            ok = size_bytes is not None and size_bytes > 0 and (on_d or not th.require_d_drive)
            err = None
            if size_bytes is None:
                err = f"Missing {kind} file: {p}"
            elif size_bytes <= 0:
                err = f"Empty {kind} file: {p}"
            elif th.require_d_drive and not on_d:
                err = f"{kind.capitalize()} path is not on D: drive: {p}"
            if err:
                artifact_failures.append(err)
                failures.append(err)
            artifact_entries.append(
                {
                    "kind": kind,
                    "path": p,
                    "exists": size_bytes is not None,
                    "size_bytes": size_bytes,
                    "on_d_drive": on_d,
                    "ok": ok,
                    "error": err,
                }
            )
    checks["artifacts"] = {
        "status": "pass" if not artifact_failures else "fail",
        "require_d_drive": th.require_d_drive,
        "files": artifact_entries,
        "reasons": artifact_failures,
    }

    # 7. P15 engine binary + DLL pin verification
    if verify_pin:
        pin_res = verify_engine_pin(
            pin_path or DEFAULT_PIN_PATH,
            check_version=check_version,
            check_dlls=check_dlls,
            hash_fn=d.hash_fn,
            run_version_fn=d.run_version_fn,
        )
        checks["engine_pin"] = pin_res
        if pin_res["status"] != "pass":
            for mismatch in pin_res.get("mismatches") or [pin_res.get("error") or "engine pin verification failed"]:
                failures.append(f"Engine pin: {mismatch}")
        elif pin_res.get("skipped"):
            warnings.append(f"Engine pin skipped sub-checks: {', '.join(pin_res['skipped'])}")
    else:
        checks["engine_pin"] = {"status": "skipped", "reason": f"Skipped for profile={profile}"}

    passed = len(failures) == 0
    status = "fail" if not passed else ("warn" if warnings else "pass")
    return {
        "schema_version": "preflight-v1",
        "timestamp_utc": _utc_now_iso(),
        "profile": profile,
        "passed": passed,
        "status": status,
        "exit_code": EXIT_PASS if passed else EXIT_REFUSED,
        "failures": failures,
        "warnings": warnings,
        "checks": checks,
        "telemetry_bridge": telemetry_bridge,
        "note_no_system_changes": "Read-only check: no Windows settings, pagefile, files, or processes were modified.",
    }


def format_report_text(report: dict[str, Any], *, print_status: bool = False) -> str:
    lines: list[str] = []
    checks = report.get("checks") or {}
    if print_status:
        verdict = "WOULD PASS" if report["passed"] else "WOULD REFUSE"
        lines.append(f"LeanLLM-6GB System Status [{report['profile']}] — preflight {verdict} ({report['timestamp_utc']})")
    else:
        verdict = "PASS" if report["passed"] else "REFUSED"
        lines.append(f"LeanLLM-6GB Preflight [{report['profile']}]: {verdict} ({report['timestamp_utc']})")

    for key, label in (("disk_c", "Disk C:"), ("disk_d", "Disk D:")):
        info = checks.get(key) or {}
        free = info.get("free_gb")
        total = info.get("total_gb")
        lines.append(f"  {label:<10} [{info.get('status', '?').upper():<7}] {free if free is not None else 'N/A'} / {total if total is not None else 'N/A'} GB free")

    mem = checks.get("memory") or {}
    lines.append(
        f"  {'Commit':<10} [{mem.get('status', '?').upper():<7}] "
        f"{mem.get('commit_used_gb', 'N/A')} / {mem.get('commit_limit_gb', 'N/A')} GiB "
        f"(headroom={mem.get('commit_headroom_gb', 'N/A')} GiB, peak={mem.get('commit_peak_gb', 'N/A')} GiB)"
    )
    lines.append(
        f"  {'RAM/Cache':<10}          avail={mem.get('ram_avail_gb', 'N/A')} / {mem.get('ram_total_gb', 'N/A')} GiB, "
        f"sys_cache={mem.get('sys_cache_gb', 'N/A')} GiB, swap_used={mem.get('swap_used_gb', 'N/A')} / {mem.get('swap_total_gb', 'N/A')} GiB"
    )

    gpu = checks.get("gpu") or {}
    lines.append(
        f"  {'GPU':<10} [{gpu.get('status', '?').upper():<7}] "
        f"{gpu.get('gpu_name', 'N/A')} free={gpu.get('vram_free_mb', 'N/A')} / {gpu.get('vram_total_mb', 'N/A')} MiB, "
        f"temp={gpu.get('gpu_temp_c', 'N/A')} C, power={gpu.get('gpu_power_w', 'N/A')} W ({gpu.get('gpu_source', 'N/A')})"
    )

    procs = checks.get("processes") or {}
    lines.append(f"  {'Processes':<10} [{procs.get('status', '?').upper():<7}] stray={len(procs.get('stray') or [])}")

    ports = checks.get("ports") or {}
    lines.append(f"  {'Ports':<10} [{ports.get('status', '?').upper():<7}] checked={ports.get('checked')} occupied={len(ports.get('occupied') or [])}")

    bridge = report.get("telemetry_bridge") or {}
    lines.append(f"  {'Bridge':<10} [INFO   ] 127.0.0.1:8787 listening={bridge.get('listening')}")

    artifacts = checks.get("artifacts") or {}
    files = artifacts.get("files") or []
    ok_count = sum(1 for item in files if item.get("ok"))
    lines.append(f"  {'Artifacts':<10} [{artifacts.get('status', '?').upper():<7}] {ok_count}/{len(files)} verified on D:")

    pin = checks.get("engine_pin") or {}
    pin_status = pin.get("status", "?")
    if pin_status == "skipped":
        lines.append(f"  {'EnginePin':<10} [SKIPPED] {pin.get('reason', '')}")
    else:
        checked = pin.get("files_checked") or []
        ok_files = sum(1 for item in checked if item.get("ok"))
        lines.append(
            f"  {'EnginePin':<10} [{pin_status.upper():<7}] {pin.get('expected_build')} ({pin.get('expected_commit')}), "
            f"files={ok_files}/{len(checked)}"
        )

    if report.get("warnings"):
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  - WARN: {w}")
    if report.get("failures"):
        lines.append("Refusal reasons:")
        for f in report["failures"]:
            lines.append(f"  - FAIL: {f}")
    lines.append(report["note_no_system_changes"])
    return "\n".join(lines)


def _parse_ports(raw: str) -> tuple[int, ...]:
    ports: list[int] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            continue
        port = int(text)
        if not (1 <= port <= 65535):
            raise ValueError(f"Invalid TCP port: {port}")
        ports.append(port)
    return tuple(ports)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LeanLLM-6GB read-only preflight safety gate (P5 + P15)")
    parser.add_argument("--profile", choices=sorted(PROFILE_THRESHOLDS.keys()), default="qwen4_35b_mmap")
    parser.add_argument("--print-status", action="store_true", help="Inspect safely and exit 0 without modifying system state")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    parser.add_argument("--verify-pin-only", action="store_true", help="Verify only configs/engine_pin.json (P15)")
    parser.add_argument("--pin-path", default=str(DEFAULT_PIN_PATH), help="Path to engine_pin.json")
    parser.add_argument("--skip-engine-pin", action="store_true", help="Skip llama-server pin verification")
    parser.add_argument("--skip-dll-hashes", action="store_true", help="Skip runtime DLL SHA-256 hashing (faster; weaker)")
    parser.add_argument("--skip-version-check", action="store_true", help="Skip running `llama-server.exe --version`")
    parser.add_argument("--ports", default="8080,8095", help="Comma-separated engine TCP ports that must be free")
    parser.add_argument("--model-path", action="append", default=None, help="Model file path to verify (repeatable)")
    parser.add_argument("--lora-path", action="append", default=None, help="LoRA file path to verify (repeatable)")
    parser.add_argument("--no-require-d-drive", action="store_true", help="Allow model/LoRA paths outside D:")
    parser.add_argument("--min-c-free-gb", type=float, default=None)
    parser.add_argument("--warn-c-free-gb", type=float, default=None)
    parser.add_argument("--min-d-free-gb", type=float, default=None)
    parser.add_argument("--warn-d-free-gb", type=float, default=None)
    parser.add_argument("--min-commit-headroom-gb", type=float, default=None)
    parser.add_argument("--warn-commit-headroom-gb", type=float, default=None)
    parser.add_argument("--max-commit-pct", type=float, default=None)
    parser.add_argument("--min-ram-avail-gb", type=float, default=None)
    parser.add_argument("--warn-ram-avail-gb", type=float, default=None)
    parser.add_argument("--min-vram-free-mb", type=float, default=None)
    parser.add_argument("--warn-vram-free-mb", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_pin_only:
        pin_report = verify_engine_pin(
            args.pin_path,
            check_version=not args.skip_version_check,
            check_dlls=not args.skip_dll_hashes,
        )
        if args.json:
            print(json.dumps(pin_report, indent=2))
        else:
            print(
                f"Engine Pin [{pin_report['status'].upper()}]: "
                f"{pin_report.get('expected_build')} ({pin_report.get('expected_commit')}) "
                f"pin={pin_report['pin_path']}"
            )
            for item in pin_report.get("files_checked") or []:
                state = "OK" if item.get("ok") else "FAIL"
                print(f"  [{state}] {item['name']} size={item.get('actual_size_bytes')} sha256={str(item.get('actual_sha256'))[:16]}...")
            for m in pin_report.get("mismatches") or []:
                print(f"  - FAIL: {m}")
        return EXIT_PASS if pin_report["status"] == "pass" else EXIT_REFUSED

    try:
        ports = _parse_ports(args.ports)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    th = PreflightThresholds(**vars(PROFILE_THRESHOLDS[args.profile]))
    overrides = {
        "min_c_free_gb": args.min_c_free_gb,
        "warn_c_free_gb": args.warn_c_free_gb,
        "min_d_free_gb": args.min_d_free_gb,
        "warn_d_free_gb": args.warn_d_free_gb,
        "min_commit_headroom_gb": args.min_commit_headroom_gb,
        "warn_commit_headroom_gb": args.warn_commit_headroom_gb,
        "max_commit_pct": args.max_commit_pct,
        "min_ram_avail_gb": args.min_ram_avail_gb,
        "warn_ram_avail_gb": args.warn_ram_avail_gb,
        "min_vram_free_mb": args.min_vram_free_mb,
        "warn_vram_free_mb": args.warn_vram_free_mb,
    }
    for attr, val in overrides.items():
        if val is not None:
            setattr(th, attr, val)
    if args.no_require_d_drive:
        th.require_d_drive = False

    verify_pin = False if args.skip_engine_pin else None
    report = run_preflight(
        profile=args.profile,
        thresholds=th,
        ports=ports,
        model_paths=args.model_path,
        lora_paths=args.lora_path,
        pin_path=args.pin_path,
        verify_pin=verify_pin,
        check_version=not args.skip_version_check,
        check_dlls=not args.skip_dll_hashes,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report_text(report, print_status=args.print_status))

    if args.print_status:
        return EXIT_PASS
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
