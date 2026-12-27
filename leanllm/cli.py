"""LeanLLM v0.1.0 Command-Line Interface.

Commands:
  leanllm run    --model <gguf> [--frozen-config <path>]
  leanllm attach --backend llamacpp|ollama|openai --url <url>
  leanllm doctor [--backend llamacpp|ollama|openai] [--url <url>] [--json] [--strict]
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import psutil

from leanllm import __version__
from leanllm.assets import resolve_frozen_config_path
from leanllm.config import (
    REPO_ROOT,
    EngineProfile,
    build_canonical_config_payload,
    default_backend_flags,
    default_request_defaults,
    get_profile,
    load_frozen_profile,
    load_local_config,
    normalize_url_safe,
    parse_engine_fingerprint,
)
from leanllm.freeze import compute_config_hash_full
from leanllm.lifecycle import (
    ProcessTracker,
    assert_port_free,
    make_engine_status_provider,
    redact_secret_text,
    wait_for_engine_health,
)
from leanllm.tokens import (
    format_startup_banner,
    resolve_gateway_token,
    resolve_state_dir,
)
from server.adapters import create_adapter
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig, load_engine_key_file, validate_bind_config

_HTTP = "http"


def _port_in_use(host: str, port: int) -> bool:
    try:
        assert_port_free(host, port, role="probe")
        return False
    except RuntimeError:
        return True


def _display_base_url(host: str, port: int) -> str:
    display_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{_HTTP}://{display_host}:{port}"


def _read_gpu_vram() -> dict[str, Any]:
    nvml_err: str | None = None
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
            "source": "nvml",
            "gpu_name": name,
            "vram_used_mb": round(mem.used / (1024 * 1024), 1),
            "vram_total_mb": round(mem.total / (1024 * 1024), 1),
            "vram_free_mb": round(mem.free / (1024 * 1024), 1),
        }
    except Exception as exc:
        nvml_err = str(exc)

    # Fallback: query nvidia-smi when nvidia-ml-py / pynvml is not installed.
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            line = (proc.stdout or "").strip().splitlines()[0] if (proc.stdout or "").strip() else ""
            if proc.returncode == 0 and line:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    return {
                        "available": True,
                        "source": "nvidia-smi",
                        "gpu_name": parts[0],
                        "vram_used_mb": round(float(parts[1]), 1),
                        "vram_total_mb": round(float(parts[2]), 1),
                        "vram_free_mb": round(float(parts[3]), 1),
                    }
        except Exception as smi_exc:
            return {"available": False, "reason": f"nvml: {nvml_err}; nvidia-smi: {smi_exc}"}

    return {"available": False, "reason": nvml_err or "No supported NVIDIA GPU interface found"}


def _extract_ollama_show_context(show_payload: dict[str, Any]) -> int | None:
    """Return explicit num_ctx / *.context_length ONLY if reported; never fabricate 4096."""
    params_text = str(show_payload.get("parameters") or "")
    for line in params_text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].lower() == "num_ctx":
            try:
                val = int(parts[1])
                if val > 0:
                    return val
            except ValueError:
                pass
    model_info = show_payload.get("model_info")
    if isinstance(model_info, dict):
        for k, v in model_info.items():
            if k.endswith(".context_length") and isinstance(v, int) and v > 0:
                return v
    if isinstance(show_payload.get("num_ctx"), int) and int(show_payload["num_ctx"]) > 0:
        return int(show_payload["num_ctx"])
    return None


def _probe_ollama_context(client: httpx.Client) -> tuple[int | None, str, dict[str, Any]]:
    """Discover Ollama context length from `/api/ps` first, then `/api/show` on real model name."""
    # 1. Active running models via /api/ps
    try:
        r_ps = client.get("/api/ps")
        if r_ps.status_code == 200:
            ps_models = r_ps.json().get("models") or []
            for entry in ps_models:
                if isinstance(entry, dict):
                    ctx_len = entry.get("context_length")
                    if isinstance(ctx_len, int) and ctx_len > 0:
                        return ctx_len, "ollama_api_ps", {
                            "model": entry.get("name"),
                            "context_length": ctx_len,
                            "source": "ollama_api_ps",
                            "is_default_4k": ctx_len <= 4096,
                        }
    except Exception:
        pass

    # 2. Fallback: actual first model name from /api/tags -> /api/show (NEVER "default")
    try:
        r_tags = client.get("/api/tags")
        models = (r_tags.json().get("models") or []) if r_tags.status_code == 200 else []
        first_model = models[0].get("name") if (models and isinstance(models[0], dict)) else None
        if first_model:
            r_show = client.post("/api/show", json={"name": first_model})
            if r_show.status_code == 200:
                ctx_len = _extract_ollama_show_context(r_show.json())
                if ctx_len is not None:
                    return ctx_len, "ollama_api_show", {
                        "model": first_model,
                        "context_length": ctx_len,
                        "source": "ollama_api_show",
                        "is_default_4k": ctx_len <= 4096,
                    }
    except Exception:
        pass

    return None, "unknown", {
        "model": None,
        "context_length": None,
        "source": "unknown",
        "is_default_4k": None,
        "reason": "Ollama did not report context_length in /api/ps or explicit /api/show parameters",
    }


def run_doctor(
    *,
    backend: str = "llamacpp",
    url: str | None = None,
    gateway_port: int = 8787,
    engine_port: int = 8080,
    api_key_file: str | None = None,
    local_config: str | None = None,
) -> dict[str, Any]:
    """Inspect engine, VRAM, RAM, ports, flags, and context size truthfully."""
    raw_url = url or f"{_HTTP}://127.0.0.1:{engine_port}"
    target_url = normalize_url_safe(raw_url)
    engine_key: str | None = None
    if backend != "ollama":
        key_file = api_key_file or load_local_config(local_config, warn_ignored=False).get("api_key_file")
        if key_file:
            engine_key = load_engine_key_file(key_file, repo_root=REPO_ROOT)
    adapter = create_adapter(backend, target_url, engine_api_key=engine_key)
    adapter.base_url = target_url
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
            "gateway_port": gateway_port,
            "engine_port": engine_port,
            "gateway_port_in_use": _port_in_use("127.0.0.1", gateway_port),
            "engine_port_in_use": _port_in_use("127.0.0.1", engine_port),
        },
        "engine_reachable": False,
        "context_size": None,
        "context_limit_source": "unknown",
        "warnings": [],
        "ok": False,
    }

    try:
        with httpx.Client(base_url=target_url, timeout=3.0) as client:
            r = client.get(adapter.health_path())
            report["engine_reachable"] = r.status_code == 200
            report["engine_http_status"] = r.status_code

            if adapter.backend_type == "llamacpp":
                # Attach engine key ONLY on /props probe (never on unauth /health, never printed/returned).
                rp = client.get("/props", headers=adapter.upstream_headers())
                if rp.status_code == 200:
                    props = rp.json()
                    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
                    if isinstance(n_ctx, int) and n_ctx > 0:
                        report["context_size"] = n_ctx
                        report["context_limit_source"] = "llamacpp_props"
                    report["total_slots"] = props.get("total_slots")
                elif rp.status_code == 401:
                    report["warnings"].append(
                        "llama.cpp /props returned 401; pass --api-key-file (or set api_key_file in local.json) to read context_size."
                    )
            elif adapter.backend_type == "ollama":
                ctx_len, ctx_src, chk = _probe_ollama_context(client)
                report["context_size"] = ctx_len
                report["context_limit_source"] = ctx_src
                report["ollama_context_check"] = chk
                if chk.get("is_default_4k") is True:
                    report["warnings"].append(
                        f"Ollama context_length is {ctx_len} (<= 4096). "
                        "Set OLLAMA_CONTEXT_LENGTH=32768 before starting Ollama."
                    )
                elif ctx_len is None:
                    report["warnings"].append(chk.get("reason", "Ollama context_length unknown."))
    except Exception as exc:
        report["engine_reachable"] = False
        report["engine_error"] = type(exc).__name__
        report["warnings"].append(f"Backend not reachable at {target_url}: {type(exc).__name__}")

    report["ok"] = bool(report["engine_reachable"])
    if vm.available / (1024**3) < 2.0:
        report["warnings"].append("Available RAM is under 2.0 GB.")
    return report


def _cmd_init(args: argparse.Namespace) -> int:
    """Create or update ~/.leanllm/local.json (paths only) for zero-flag `leanllm run`."""
    out_path = Path(args.out).expanduser() if args.out else (resolve_state_dir() / "local.json")
    if out_path.exists() and not args.force:
        if args.non_interactive or not sys.stdin.isatty():
            raise SystemExit(
                f"Error: {out_path} already exists. Pass --force to overwrite."
            )
        ans = input(f"{out_path} already exists. Overwrite? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted without modifying existing config.")
            return 1

    detected_exe = shutil.which("llama-server") or "llama-server"
    engine_exe = (args.engine_exe or "").strip()
    model_path = (args.model or "").strip()
    lora_path = (args.lora or "").strip()
    api_key_file = (args.api_key_file or "").strip()

    if not args.non_interactive and sys.stdin.isatty():
        if not engine_exe:
            entered = input(f"Path to llama-server executable [{detected_exe}]: ").strip().strip('"')
            engine_exe = entered or detected_exe
        if not model_path:
            model_path = input("Path to GGUF model file (required): ").strip().strip('"')
        if args.lora is None:
            lora_path = input("Path to optional LoRA GGUF file (Enter to skip): ").strip().strip('"')
        if args.api_key_file is None:
            api_key_file = input("Path to optional engine API key file outside repo (Enter to skip): ").strip().strip('"')
    elif not engine_exe:
        engine_exe = detected_exe

    if not model_path:
        raise SystemExit("Error: --model <gguf> is required.")

    if api_key_file:
        key_p = Path(api_key_file).expanduser()
        if key_p.is_file():
            try:
                load_engine_key_file(str(key_p), repo_root=REPO_ROOT)
            except Exception as exc:
                raise SystemExit(f"Error: invalid --api-key-file: {exc}") from exc

    payload: dict[str, str] = {
        "engine_exe": engine_exe,
        "model_path": model_path,
    }
    if lora_path:
        payload["lora_path"] = lora_path
    if api_key_file:
        payload["api_key_file"] = api_key_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)

    print(f"Saved local config to {out_path}")
    try:
        frozen_p = resolve_frozen_config_path(None)
        _, frozen_meta = load_frozen_profile(frozen_p)
        if bool((frozen_meta.get("backend_flags") or {}).get("lora_enabled", False)) and not lora_path:
            print(
                "[NOTE] Bundled frozen_v010.json expects lora_enabled=True. "
                "When running without a LoRA, use: leanllm run --ignore-frozen",
                file=sys.stderr,
            )
    except Exception:
        pass
    print("Next steps:")
    print("  1) leanllm run")
    print("  2) Open http://127.0.0.1:8787/")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    try:
        report = run_doctor(
            backend=args.backend,
            url=args.url,
            gateway_port=args.gateway_port,
            engine_port=args.engine_port,
            api_key_file=args.api_key_file,
            local_config=args.local_config,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"LeanLLM doctor v{report['version']} | backend={report['backend']['backend_type']} ({report['backend']['base_url']})")
        print(
            f"  Engine reachable: {report['engine_reachable']} | "
            f"context_size: {report['context_size']} ({report['context_limit_source']})"
        )
        print(f"  RAM: {report['ram']['available_gb']} GB free / {report['ram']['total_gb']} GB total")
        if report["gpu"].get("available"):
            g = report["gpu"]
            print(f"  GPU: {g['gpu_name']} ({g['vram_used_mb']}/{g['vram_total_mb']} MiB VRAM)")
        else:
            print(f"  GPU: N/A ({report['gpu'].get('reason')})")
        for w in report["warnings"]:
            print(f"  [WARN] {w}")
    if args.strict and not report["ok"]:
        return 1
    return 0


def _resolve_profile_for_run(args: argparse.Namespace) -> tuple[EngineProfile, dict[str, Any], dict[str, Any], str, list[str]]:
    """Resolve active profile using strict frozen-first precedence + CLI overrides."""
    config_source = "profile_default"
    profile: EngineProfile | None = None
    req_defaults: dict[str, Any] | None = None
    be_flags: dict[str, Any] | None = None

    if args.frozen_config:
        cfg_path = resolve_frozen_config_path(args.frozen_config)
        profile, manifest = load_frozen_profile(cfg_path)
        req_defaults = dict(manifest["request_defaults"])
        be_flags = dict(manifest["backend_flags"])
        config_source = "frozen"
    elif not args.ignore_frozen:
        try:
            cfg_path = resolve_frozen_config_path(None)
        except FileNotFoundError:
            cfg_path = None
        if cfg_path is not None:
            if args.profile and args.profile.strip().lower() != "loq-6gb":
                raise SystemExit(
                    f"Error: frozen config exists ({cfg_path}); refusing --profile {args.profile!r} "
                    "without --ignore-frozen."
                )
            profile, manifest = load_frozen_profile(cfg_path)
            req_defaults = dict(manifest["request_defaults"])
            be_flags = dict(manifest["backend_flags"])
            config_source = "frozen"

    if profile is None:
        profile = get_profile(args.profile or "loq-6gb")
        req_defaults = default_request_defaults(profile)
        be_flags = default_backend_flags()
        if not args.dry_run:
            print(
                f"[WARN] No frozen_v010.json found; running unfrozen profile {profile.name!r}.",
                file=sys.stderr,
            )

    override_map: dict[str, Any] = {}
    for arg_attr, field_name in (
        ("ctx_size", "ctx_size"),
        ("cache_ram", "cache_ram"),
        ("ctx_checkpoints", "ctx_checkpoints"),
        ("checkpoint_min_step", "checkpoint_min_step"),
        ("reasoning_budget", "reasoning_budget"),
        ("reasoning_preserve", "reasoning_preserve"),
        ("top_k", "top_k"),
        ("temp", "temp"),
    ):
        val = getattr(args, arg_attr, None)
        if val is not None:
            override_map[field_name] = val

    if override_map:
        profile = replace(profile, **override_map)
        req_defaults = default_request_defaults(profile)
        config_source = f"{config_source}+override"
        print(
            f"[WARN] CLI override(s) applied ({', '.join(sorted(override_map))}); "
            "recomputing config_hash (frozen gates invalidated for this run).",
            file=sys.stderr,
        )

    assert req_defaults is not None and be_flags is not None
    return profile, req_defaults, be_flags, config_source, sorted(override_map.keys())


def _install_signal_handlers(tracker: ProcessTracker) -> dict[int, Any]:
    previous: dict[int, Any] = {}

    def _handle(signum: int, _frame: Any) -> None:
        tracker.stop_all()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle)
        except (ValueError, OSError):
            pass
    return previous


def _restore_signal_handlers(previous: dict[int, Any]) -> None:
    for sig, handler in previous.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def _cmd_attach(args: argparse.Namespace) -> int:
    try:
        normalized_url = normalize_url_safe(args.url)
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from exc

    local_cfg = load_local_config(args.local_config)
    if not args.dry_run:
        # Validate non-loopback auth and port availability before persisting a token file.
        import os

        explicit_tok = (args.gateway_token or "").strip() or os.environ.get("LEANLLM_GATEWAY_TOKEN", "").strip()
        validate_bind_config(args.host, explicit_tok or None)
        try:
            assert_port_free(args.host, args.port, role="gateway")
        except RuntimeError as exc:
            raise SystemExit(f"Error: {exc}") from exc

    tok_res = resolve_gateway_token(
        args.gateway_token,
        bind_host=args.host,
        dry_run=bool(args.dry_run),
    )

    engine_key: str | None = None
    key_file = args.api_key_file or local_cfg.get("api_key_file")
    if key_file:
        engine_key = load_engine_key_file(key_file, repo_root=REPO_ROOT)

    adapter = create_adapter(args.backend, normalized_url, mode="attach", engine_api_key=engine_key)
    adapter.base_url = normalized_url

    be_flags = default_backend_flags(
        allow_compaction=bool(args.allow_compaction),
        allow_nonstream_retry=bool(args.allow_nonstream_retry),
        context_limit_override=args.context_limit,
        lora_enabled=False,
        request_timeout_s=float(args.request_timeout),
    )
    canonical = build_canonical_config_payload(
        backend_type=adapter.backend_type,
        engine_args={},
        request_defaults={},
        backend_flags=be_flags,
    )
    config_hash_full = compute_config_hash_full(canonical)
    config_hash = config_hash_full[:16]
    base_url = _display_base_url(args.host, args.port)

    if args.dry_run:
        print(json.dumps({
            "mode": "attach",
            "base_url": base_url,
            "adapter": adapter.descriptor(),
            "bind": f"{args.host}:{args.port}",
            "token_source": tok_res.token_source,
            "token_file": str(tok_res.token_file) if tok_res.token_file else None,
            "token_created": tok_res.token_created,
            "gateway_token_configured": True,
            "engine_key_loaded": engine_key is not None,
            "config_hash": config_hash,
            "config_hash_full": config_hash_full,
            "request_timeout_s": float(args.request_timeout),
        }, indent=2))
        return 0

    sec = GatewaySecurityConfig(
        bind_host=args.host,
        port=args.port,
        gateway_token=tok_res.token,
        log_prompt_content=bool(args.log_prompt_content),
    )

    if adapter.backend_type == "ollama":
        doc = run_doctor(backend="ollama", url=normalized_url, gateway_port=args.port)
        ollama_check = doc.get("ollama_context_check")
        if ollama_check and ollama_check.get("is_default_4k") is True:
            print(
                f"[WARN] Ollama context_length is {ollama_check['context_length']} (<= 4096). "
                "Set OLLAMA_CONTEXT_LENGTH=32768 before starting Ollama.",
                file=sys.stderr,
            )

    print(format_startup_banner(base_url=base_url, resolution=tok_res, quiet=bool(args.quiet)), flush=True)

    import uvicorn

    app = create_gateway_app(
        adapter,
        sec,
        allow_nonstream_retry=bool(args.allow_nonstream_retry),
        context_limit_override=args.context_limit,
        allow_compaction=bool(args.allow_compaction),
        config_hash=config_hash,
        engine_status_provider=None,
        request_timeout_s=float(args.request_timeout),
    )
    uvicorn.run(app, host=sec.bind_host, port=sec.port)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    local_cfg = load_local_config(args.local_config)
    model_path = args.model or local_cfg.get("model_path")
    if not model_path:
        raise SystemExit("Error: --model <gguf> is required (or set model_path in configs/local.json).")

    if not args.dry_run:
        # Validate non-loopback auth and port availability before persisting a token file.
        import os

        explicit_tok = (args.gateway_token or "").strip() or os.environ.get("LEANLLM_GATEWAY_TOKEN", "").strip()
        validate_bind_config(args.host, explicit_tok or None)
        try:
            assert_port_free("127.0.0.1", args.engine_port, role="engine")
            assert_port_free(args.host, args.port, role="gateway")
        except RuntimeError as exc:
            raise SystemExit(f"Error: {exc}") from exc

    tok_res = resolve_gateway_token(
        args.gateway_token,
        bind_host=args.host,
        dry_run=bool(args.dry_run),
    )

    key_file = args.api_key_file or local_cfg.get("api_key_file")
    engine_key: str | None = None
    if key_file:
        engine_key = load_engine_key_file(key_file, repo_root=REPO_ROOT)

    try:
        profile, req_defaults, be_flags, config_source, overridden_fields = _resolve_profile_for_run(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    engine_exe = args.engine_exe or local_cfg.get("engine_exe") or "llama-server"
    lora_path = args.lora or local_cfg.get("lora_path")
    frozen_lora_enabled = bool(be_flags.get("lora_enabled", False))
    actual_lora_enabled = bool(lora_path)
    if config_source.startswith("frozen") and actual_lora_enabled != frozen_lora_enabled:
        if args.lora:
            overridden_fields = sorted(set(overridden_fields) | {"lora_enabled"})
            config_source = "frozen+override"
            print(
                f"[WARN] CLI --lora overrides frozen lora_enabled={frozen_lora_enabled} -> {actual_lora_enabled}; "
                "recomputing config_hash (frozen gates invalidated for this run).",
                file=sys.stderr,
            )
        else:
            raise SystemExit(
                f"Error: frozen config expects backend_flags.lora_enabled={frozen_lora_enabled}, "
                f"but local config resolved lora_enabled={actual_lora_enabled}. "
                "Update local.json, pass --lora explicitly, or pass --ignore-frozen."
            )
    engine_cmd = profile.to_llama_server_args(
        model_path=model_path,
        engine_exe=engine_exe,
        lora_path=lora_path,
        api_key_file=str(Path(key_file).resolve()) if key_file else None,
        host="127.0.0.1",
        port=args.engine_port,
    )
    engine_url = normalize_url_safe(f"{_HTTP}://127.0.0.1:{args.engine_port}")
    adapter = create_adapter("llamacpp", engine_url, mode="managed", engine_api_key=engine_key)
    adapter.base_url = engine_url

    eff_flags = dict(be_flags)
    eff_flags["allow_compaction"] = bool(args.allow_compaction)
    eff_flags["allow_nonstream_retry"] = bool(args.allow_nonstream_retry)
    eff_flags["context_limit_override"] = args.context_limit
    eff_flags["lora_enabled"] = bool(lora_path)
    eff_flags["request_timeout_s"] = float(args.request_timeout)

    canonical = build_canonical_config_payload(
        backend_type="llamacpp",
        engine_args=engine_cmd,
        request_defaults=req_defaults,
        backend_flags=eff_flags,
    )
    config_hash_full = compute_config_hash_full(canonical)
    config_hash = config_hash_full[:16]
    fingerprint = parse_engine_fingerprint(engine_cmd, request_defaults=req_defaults)
    base_url = _display_base_url(args.host, args.port)

    if args.dry_run:
        print(json.dumps({
            "mode": "managed",
            "base_url": base_url,
            "profile": profile.name,
            "config_source": config_source,
            "overridden_fields": overridden_fields,
            "config_hash": config_hash,
            "config_hash_full": config_hash_full,
            "fingerprint": fingerprint,
            "engine_cmd": engine_cmd,
            "adapter": adapter.descriptor(),
            "bind": f"{args.host}:{args.port}",
            "token_source": tok_res.token_source,
            "token_file": str(tok_res.token_file) if tok_res.token_file else None,
            "token_created": tok_res.token_created,
            "gateway_token_configured": True,
            "engine_key_loaded": engine_key is not None,
            "request_timeout_s": float(args.request_timeout),
        }, indent=2))
        return 0

    sec = GatewaySecurityConfig(
        bind_host=args.host,
        port=args.port,
        gateway_token=tok_res.token,
        log_prompt_content=bool(args.log_prompt_content),
    )

    pid_file = resolve_state_dir() / "pids" / f"{args.port}.json"
    tracker = ProcessTracker(pid_file=pid_file)
    prev_signals = _install_signal_handlers(tracker)
    try:
        proc = subprocess.Popen(engine_cmd)
        tracker.register("engine", proc)
        try:
            wait_for_engine_health(
                proc,
                engine_url,
                headers=adapter.upstream_headers(),
                timeout_s=float(args.startup_timeout),
                secret_to_redact=engine_key,
            )
        except RuntimeError as exc:
            msg = redact_secret_text(str(exc), engine_key)
            raise SystemExit(f"Error: {msg}") from exc

        print(format_startup_banner(base_url=base_url, resolution=tok_res, quiet=bool(args.quiet)), flush=True)

        import uvicorn

        app = create_gateway_app(
            adapter,
            sec,
            allow_nonstream_retry=bool(args.allow_nonstream_retry),
            context_limit_override=args.context_limit,
            allow_compaction=bool(args.allow_compaction),
            config_hash=config_hash,
            engine_status_provider=make_engine_status_provider(proc),
            request_timeout_s=float(args.request_timeout),
        )
        uvicorn.run(app, host=sec.bind_host, port=sec.port)
    finally:
        tracker.stop_all()
        _restore_signal_handlers(prev_signals)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="leanllm", description="LeanLLM v0.1.0 local gateway & telemetry CLI")
    parser.add_argument("--version", action="version", version=f"leanllm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Start and supervise llama-server + LeanLLM gateway")
    p_run.add_argument("--model", help="Path to GGUF model file (or set in configs/local.json)")
    p_run.add_argument("--lora", help="Optional LoRA GGUF path")
    p_run.add_argument("--frozen-config", help="Path to frozen_v010.json manifest")
    p_run.add_argument("--ignore-frozen", action="store_true", default=False, help="Ignore frozen_v010.json and use --profile")
    p_run.add_argument("--profile", default=None, help="Hardware profile fallback when unfrozen (default: loq-6gb)")
    p_run.add_argument("--engine-exe", help="Path to llama-server executable")
    p_run.add_argument("--engine-port", type=int, default=8080)
    p_run.add_argument("--api-key-file", help="Path to engine API key file (must be outside repo)")
    p_run.add_argument("--gateway-token", help="Gateway bearer token for callers (overrides env & persisted file)")
    p_run.add_argument("--host", default="127.0.0.1")
    p_run.add_argument("--port", type=int, default=8787)
    p_run.add_argument("--local-config", help="Optional path to local.json (paths only)")
    p_run.add_argument("--request-timeout", type=float, default=600.0, help="Upstream read timeout in seconds (default: 600)")
    p_run.add_argument("--startup-timeout", type=float, default=120.0, help="Engine health readiness timeout in seconds (default: 120)")
    p_run.add_argument("--context-limit", type=int, default=None, help="Optional explicit context limit override")
    p_run.add_argument("--allow-compaction", action="store_true", default=False)
    p_run.add_argument("--allow-nonstream-retry", action="store_true", default=False)
    p_run.add_argument("--log-prompt-content", action="store_true", default=False)
    p_run.add_argument("--quiet", action="store_true", default=False)
    p_run.add_argument("--dry-run", action="store_true", default=False)
    # Explicit tuning overrides (default None so frozen values are preserved unless passed)
    p_run.add_argument("--ctx-size", type=int, default=None)
    p_run.add_argument("--cache-ram", type=int, default=None)
    p_run.add_argument("--ctx-checkpoints", type=int, default=None)
    p_run.add_argument("--checkpoint-min-step", type=int, default=None)
    p_run.add_argument("--reasoning-budget", type=int, default=None)
    preserve_grp = p_run.add_mutually_exclusive_group()
    preserve_grp.add_argument("--reasoning-preserve", dest="reasoning_preserve", action="store_true", default=None)
    preserve_grp.add_argument("--no-reasoning-preserve", dest="reasoning_preserve", action="store_false", default=None)
    p_run.add_argument("--top-k", type=int, default=None)
    p_run.add_argument("--temp", type=float, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_att = sub.add_parser("attach", help="Attach LeanLLM gateway to llama.cpp, Ollama, or OpenAI-compatible server")
    p_att.add_argument("--backend", required=True, choices=["llamacpp", "ollama", "openai"])
    p_att.add_argument("--url", required=True, help="Upstream server base URL")
    p_att.add_argument("--api-key-file", help="Path to engine API key file (must be outside repo)")
    p_att.add_argument("--gateway-token", help="Gateway bearer token for callers (overrides env & persisted file)")
    p_att.add_argument("--host", default="127.0.0.1")
    p_att.add_argument("--port", type=int, default=8787)
    p_att.add_argument("--local-config", help="Optional path to local.json (paths only)")
    p_att.add_argument("--request-timeout", type=float, default=600.0, help="Upstream read timeout in seconds (default: 600)")
    p_att.add_argument("--context-limit", type=int, default=None)
    p_att.add_argument("--allow-compaction", action="store_true", default=False)
    p_att.add_argument("--allow-nonstream-retry", action="store_true", default=False)
    p_att.add_argument("--log-prompt-content", action="store_true", default=False)
    p_att.add_argument("--quiet", action="store_true", default=False)
    p_att.add_argument("--dry-run", action="store_true", default=False)
    p_att.set_defaults(func=_cmd_attach)

    p_init = sub.add_parser("init", help="Write ~/.leanllm/local.json (paths only) so `leanllm run` needs no flags")
    p_init.add_argument("--engine-exe", default=None, help="Path to llama-server executable")
    p_init.add_argument("--model", default=None, help="Path to GGUF model file")
    p_init.add_argument("--lora", default=None, help="Optional LoRA GGUF path")
    p_init.add_argument("--api-key-file", default=None, help="Optional engine API key file path (outside repo)")
    p_init.add_argument("--out", default=None, help="Output config path (default: ~/.leanllm/local.json)")
    p_init.add_argument("--non-interactive", action="store_true", default=False, help="Do not prompt on stdin")
    p_init.add_argument("--force", action="store_true", default=False, help="Overwrite existing local config")
    p_init.set_defaults(func=_cmd_init)

    p_doc = sub.add_parser("doctor", help="Check engine, VRAM, RAM, ports, flags, and context size")
    p_doc.add_argument("--backend", default="llamacpp", choices=["llamacpp", "ollama", "openai"])
    p_doc.add_argument("--url", help="Upstream server base URL")
    p_doc.add_argument("--gateway-port", type=int, default=8787)
    p_doc.add_argument("--engine-port", type=int, default=8080)
    p_doc.add_argument("--api-key-file", default=None, help="Path to engine API key file (used only for /props probe)")
    p_doc.add_argument("--local-config", default=None, help="Optional path to local.json (paths only)")
    p_doc.add_argument("--json", action="store_true", default=False)
    p_doc.add_argument("--strict", action="store_true", default=False, help="Exit nonzero if engine is unreachable")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
