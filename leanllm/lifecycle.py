"""Engine port checks, readiness wait, PID supervision, and targeted cleanup (D17)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import psutil


def redact_secret_text(text: str, secret: str | None = None) -> str:
    """Redact any secret substring from error or log output."""
    out = text
    if secret:
        out = out.replace(secret, "<redacted>")
    return out


def assert_port_free(host: str, port: int, *, role: str) -> None:
    """Fail fast if `(host, port)` is already bound. Never kills existing processes."""
    clean_host = (host or "127.0.0.1").strip()
    if clean_host.startswith("[") and clean_host.endswith("]"):
        clean_host = clean_host[1:-1]
    family = socket.AF_INET6 if ":" in clean_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((clean_host, int(port)))
        except OSError as exc:
            raise RuntimeError(
                f"Port {port} on {host} is already in use (needed for {role}). "
                f"Stop the existing listener or choose a different port. ({type(exc).__name__})"
            ) from exc


def make_engine_status_provider(proc: subprocess.Popen[Any]) -> Callable[[], dict[str, Any]]:
    """Return a live status callback matching `CONTRACTS_GATEWAY.md` Section 2."""

    def _status() -> dict[str, Any]:
        rc = proc.poll()
        return {
            "engine_alive": rc is None,
            "engine_exit_code": rc,
            "engine_pid": proc.pid,
        }

    return _status


def wait_for_engine_health(
    proc: subprocess.Popen[Any],
    engine_url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 120.0,
    poll_interval_s: float = 0.25,
    secret_to_redact: str | None = None,
) -> None:
    """Poll `<engine_url>/health` until HTTP 200 or fail nonzero (never silently proceed)."""
    deadline = time.monotonic() + float(timeout_s)
    last_error = "no response yet"
    with httpx.Client(base_url=engine_url, timeout=2.0) as client:
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"llama-server exited early with code {rc}")
            try:
                resp = client.get("/health", headers=headers or {})
                if resp.status_code == 200:
                    return
                last_error = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_error = redact_secret_text(type(exc).__name__, secret_to_redact)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_interval_s, remaining))
    raise RuntimeError(
        f"llama-server did not become healthy within {timeout_s:.1f}s at {engine_url}/health ({last_error})"
    )


class ProcessTracker:
    """Track ONLY processes started by this `leanllm` instance using `(pid, create_time)`."""

    def __init__(self, *, pid_file: Path | None = None) -> None:
        self._entries: list[dict[str, Any]] = []
        self._pid_file = pid_file
        self._owner_pid = os.getpid()

    def register(self, role: str, proc: subprocess.Popen[Any]) -> None:
        create_time: float | None = None
        try:
            create_time = psutil.Process(proc.pid).create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            create_time = None
        self._entries.append(
            {
                "role": role,
                "pid": proc.pid,
                "create_time": create_time,
                "proc": proc,
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            }
        )
        self._write_pid_file()

    def _write_pid_file(self) -> None:
        if self._pid_file is None:
            return
        try:
            self._pid_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "owner_pid": self._owner_pid,
                "processes": [
                    {
                        "role": e["role"],
                        "pid": e["pid"],
                        "create_time": e["create_time"],
                        "started_at": e["started_at"],
                    }
                    for e in self._entries
                ],
            }
            self._pid_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    def _remove_pid_file(self) -> None:
        if self._pid_file is None or not self._pid_file.is_file():
            return
        try:
            data = json.loads(self._pid_file.read_text(encoding="utf-8"))
            if data.get("owner_pid") == self._owner_pid:
                self._pid_file.unlink(missing_ok=True)
        except Exception:
            pass

    def stop_all(self, *, graceful_timeout_s: float = 10.0, kill_timeout_s: float = 5.0) -> None:
        """Stop tracked processes (and their direct/recursive children) safely by PID + create_time."""
        for entry in reversed(self._entries):
            proc: subprocess.Popen[Any] = entry["proc"]
            pid: int = entry["pid"]
            expected_ct: float | None = entry["create_time"]

            # Verify identity before signalling to prevent PID-reuse kills.
            targets: list[psutil.Process] = []
            try:
                ps_proc = psutil.Process(pid)
                if expected_ct is not None and abs(ps_proc.create_time() - expected_ct) > 0.5:
                    continue
                targets = ps_proc.children(recursive=True) + [ps_proc]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=graceful_timeout_s)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=kill_timeout_s)
                continue

            for t in targets:
                try:
                    t.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            _, alive = psutil.wait_procs(targets, timeout=graceful_timeout_s)
            for t in alive:
                try:
                    t.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if alive:
                psutil.wait_procs(alive, timeout=kill_timeout_s)

            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=kill_timeout_s)

        self._entries.clear()
        self._remove_pid_file()
