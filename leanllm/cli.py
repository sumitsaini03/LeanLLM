"""LeanLLM v0.1.0 Command-Line Interface.

Commands:
  leanllm run    --model <gguf> --profile loq-6gb
  leanllm attach --backend llamacpp|ollama|openai --url <url>
  leanllm doctor [--backend llamacpp|ollama|openai] [--url <url>] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

from leanllm import __version__
from leanllm.config import REPO_ROOT, get_profile, load_local_config
from server.adapters import check_ollama_context_length, create_adapter
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig, load_engine_key_file, validate_bind_config

_HTTP = "http"


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def _read_gpu_vram() -> dict[str, Any]:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "available": True,
            "gpu_name": name,
            "vram_used_mb": round(mem.used / (1024 * 1024), 1),
            "vram_total_mb": round(mem.total / (1024 * 1024), 1),
            "vram_free_mb": round(mem.free / (1024 * 1024), 1),
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def run_doctor(
    *,
    backend: str = "llamacpp",
    url: str | None = None,
    gateway_port: int = 8787,
    engine_port: int = 8080,
) -> dict[str, Any]:
    """Inspect engine, VRAM, RAM, ports, flags, and context size."""
    target_url = url or f"{_HTTP}://127.0.0.1:{engine_port}"
    adapter = create_adapter(backend, target_url)
    vm = psutil.virtual_memory()
    report: dict[str, Any] = {
        "version": __version__,
        "backend": adapter.descriptor(),
        "ram": {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
            "used_pct": vm.percent,
        },
        "gpu": _read_gpu_vram(),
        "ports": {
            "gateway_8787_in_use": _port_in_use("127.0.0.1", gateway_port),
            "engine_port_in_use": _port_in_use("127.0.0.1", engine_port),
        },
        "engine_reachable": False,
        "context_size": None,
        "warnings": [],
        "ok": True,
    }

    try:
        with httpx.Client(base_url=adapter.base_url, timeout=3.0) as client:
            r = client.get(adapter.health_path())
            report["engine_reachable"] = r.status_code == 200
            report["engine_http_status"] = r.status_code

            if adapter.backend_type == "llamacpp":
                rp = client.get("/props")
                if rp.status_code == 200:
                    props = rp.json()
                    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
                    report["context_size"] = n_ctx
                    report["total_slots"] = props.get("total_slots")
            elif adapter.backend_type == "ollama":
                r_tags = client.get("/api/tags")
                models = (r_tags.json().get("models") or []) if r_tags.status_code == 200 else []
                first_model = models[0].get("name") if models else None
                if first_model:
                    r_show = client.post("/api/show", json={"name": first_model})
                    if r_show.status_code == 200:
                        chk = check_ollama_context_length(r_show.json())
                        report["context_size"] = chk.context_length
                        report["ollama_context_check"] = chk.to_dict()
                        if chk.is_default_4k:
                            report["warnings"].append(f"{chk.warning} {chk.remediation}")
    except Exception as exc:
        report["engine_reachable"] = False
        report["engine_error"] = str(exc)
        report["warnings"].append(f"Backend not reachable at {adapter.base_url}: {exc}")

    if vm.available / (1024**3) < 2.0:
        report["warnings"].append("Available RAM is under 2.0 GB.")
    return report


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(
        backend=args.backend,
        url=args.url,
        gateway_port=args.gateway_port,
        engine_port=args.engine_port,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"LeanLLM doctor v{report['version']} | backend={report['backend']['backend_type']} ({report['backend']['base_url']})")
        print(f"  Engine reachable: {report['engine_reachable']} | context_size: {report['context_size']}")
        print(f"  RAM: {report['ram']['available_gb']} GB free / {report['ram']['total_gb']} GB total")
        if report["gpu"].get("available"):
            g = report["gpu"]
            print(f"  GPU: {g['gpu_name']} ({g['vram_used_mb']}/{g['vram_total_mb']} MiB VRAM)")
        else:
            print(f"  GPU: N/A ({report['gpu'].get('reason')})")
        for w in report["warnings"]:
            print(f"  [WARN] {w}")
    return 0


def _resolve_gateway_token(cli_token: str | None) -> str:
    tok = (cli_token or os.environ.get("LEANLLM_GATEWAY_TOKEN") or "").strip()
    if tok:
        return tok
    return secrets.token_urlsafe(24)


def _cmd_attach(args: argparse.Namespace) -> int:
    local_cfg = load_local_config(args.local_config)
    gateway_token = (args.gateway_token or os.environ.get("LEANLLM_GATEWAY_TOKEN") or "").strip()
    # Validate non-loopback bind BEFORE generating an ephemeral token
    validate_bind_config(args.host, gateway_token or None)
    if not gateway_token:
        gateway_token = _resolve_gateway_token(None)

    engine_key: str | None = None
    key_file = args.api_key_file or local_cfg.get("api_key_file")
    if key_file:
        engine_key = load_engine_key_file(key_file, repo_root=REPO_ROOT)

    adapter = create_adapter(args.backend, args.url, mode="attach", engine_api_key=engine_key)
    sec = GatewaySecurityConfig(
        bind_host=args.host,
        port=args.port,
        gateway_token=gateway_token,
        log_prompt_content=bool(args.log_prompt_content),
    )

    ollama_check = None
    if adapter.backend_type == "ollama" and not args.dry_run:
        doc = run_doctor(backend="ollama", url=args.url, gateway_port=args.port)
        ollama_check = doc.get("ollama_context_check")
        if ollama_check and ollama_check.get("is_default_4k"):
            print(f"[WARN] {ollama_check['warning']}\n       {ollama_check['remediation']}", file=sys.stderr)

    if args.dry_run:
        print(json.dumps({
            "mode": "attach",
            "adapter": adapter.descriptor(),
            "bind": f"{sec.bind_host}:{sec.port}",
            "gateway_token_configured": True,
            "engine_key_loaded": engine_key is not None,
        }, indent=2))
        return 0

    import uvicorn

    app = create_gateway_app(adapter, sec)
    uvicorn.run(app, host=sec.bind_host, port=sec.port)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    local_cfg = load_local_config(args.local_config)
    model_path = args.model or local_cfg.get("model_path")
    if not model_path:
        raise SystemExit("Error: --model <gguf> is required (or set model_path in configs/local.json).")

    gateway_token = (args.gateway_token or os.environ.get("LEANLLM_GATEWAY_TOKEN") or "").strip()
    validate_bind_config(args.host, gateway_token or None)
    if not gateway_token:
        gateway_token = _resolve_gateway_token(None)

    key_file = args.api_key_file or local_cfg.get("api_key_file")
    engine_key: str | None = None
    if key_file:
        engine_key = load_engine_key_file(key_file, repo_root=REPO_ROOT)

    profile = get_profile(args.profile)
    engine_exe = args.engine_exe or local_cfg.get("engine_exe") or "llama-server"
    lora_path = args.lora or local_cfg.get("lora_path")
    engine_cmd = profile.to_llama_server_args(
        model_path=model_path,
        engine_exe=engine_exe,
        lora_path=lora_path,
        api_key_file=str(Path(key_file).resolve()) if key_file else None,
        host="127.0.0.1",
        port=args.engine_port,
    )
    engine_url = f"{_HTTP}://127.0.0.1:{args.engine_port}"
    adapter = create_adapter("llamacpp", engine_url, mode="managed", engine_api_key=engine_key)
    sec = GatewaySecurityConfig(
        bind_host=args.host,
        port=args.port,
        gateway_token=gateway_token,
        log_prompt_content=bool(args.log_prompt_content),
    )

    if args.dry_run:
        print(json.dumps({
            "mode": "managed",
            "profile": profile.name,
            "engine_cmd": engine_cmd,
            "adapter": adapter.descriptor(),
            "bind": f"{sec.bind_host}:{sec.port}",
            "gateway_token_configured": True,
            "engine_key_loaded": engine_key is not None,
        }, indent=2))
        return 0

    proc = subprocess.Popen(engine_cmd)
    try:
        # Wait briefly for llama-server startup
        deadline = time.monotonic() + 60.0
        with httpx.Client(base_url=engine_url, timeout=2.0) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise SystemExit(f"llama-server exited early with code {proc.returncode}")
                try:
                    if client.get("/health").status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.5)
        import uvicorn

        app = create_gateway_app(adapter, sec)
        uvicorn.run(app, host=sec.bind_host, port=sec.port)
    finally:
        # Stop ONLY the process we started
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="leanllm", description="LeanLLM v0.1.0 local gateway & telemetry CLI")
    parser.add_argument("--version", action="version", version=f"leanllm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Start and supervise llama-server + LeanLLM gateway")
    p_run.add_argument("--model", help="Path to GGUF model file (or set in configs/local.json)")
    p_run.add_argument("--lora", help="Optional LoRA GGUF path")
    p_run.add_argument("--profile", default="loq-6gb", help="Hardware profile (default: loq-6gb)")
    p_run.add_argument("--engine-exe", help="Path to llama-server executable")
    p_run.add_argument("--engine-port", type=int, default=8080)
    p_run.add_argument("--api-key-file", help="Path to engine API key file (must be outside repo)")
    p_run.add_argument("--gateway-token", help="Gateway bearer token for /v1/* callers")
    p_run.add_argument("--host", default="127.0.0.1")
    p_run.add_argument("--port", type=int, default=8787)
    p_run.add_argument("--local-config", help="Optional path to local.json")
    p_run.add_argument("--log-prompt-content", action="store_true", default=False)
    p_run.add_argument("--dry-run", action="store_true", default=False)
    p_run.set_defaults(func=_cmd_run)

    p_att = sub.add_parser("attach", help="Attach LeanLLM gateway to llama.cpp, Ollama, or OpenAI-compatible server")
    p_att.add_argument("--backend", required=True, choices=["llamacpp", "ollama", "openai"])
    p_att.add_argument("--url", required=True, help="Upstream server base URL")
    p_att.add_argument("--api-key-file", help="Path to engine API key file (must be outside repo)")
    p_att.add_argument("--gateway-token", help="Gateway bearer token for /v1/* callers")
    p_att.add_argument("--host", default="127.0.0.1")
    p_att.add_argument("--port", type=int, default=8787)
    p_att.add_argument("--local-config", help="Optional path to local.json")
    p_att.add_argument("--log-prompt-content", action="store_true", default=False)
    p_att.add_argument("--dry-run", action="store_true", default=False)
    p_att.set_defaults(func=_cmd_attach)

    p_doc = sub.add_parser("doctor", help="Check engine, VRAM, RAM, ports, flags, and context size")
    p_doc.add_argument("--backend", default="llamacpp", choices=["llamacpp", "ollama", "openai"])
    p_doc.add_argument("--url", help="Upstream server base URL")
    p_doc.add_argument("--gateway-port", type=int, default=8787)
    p_doc.add_argument("--engine-port", type=int, default=8080)
    p_doc.add_argument("--json", action="store_true", default=False)
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
