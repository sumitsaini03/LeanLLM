"""Unified config format, hardware profiles, fingerprint readback, and status helpers for LeanLLM v0.1.0.

Local machine paths (model GGUF, LoRA, engine binary, key file) live in an
uncommitted local config file (configs/local.json or ~/.leanllm/local.json),
never hardcoded in tracked repo files.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_CONFIG_PATHS = (
    REPO_ROOT / "configs" / "local.json",
    Path.home() / ".leanllm" / "local.json",
)

LOCAL_ONLY_KEYS: frozenset[str] = frozenset({
    "model_path",
    "lora_path",
    "engine_exe",
    "api_key_file",
})

STATUS_EXIT_CODES: dict[str, int] = {
    "PASS": 0,
    "FAIL": 1,
    "INCOMPLETE": 2,
    "UNTESTED": 3,
    "BLOCKED": 4,
}

_EXCLUDED_HASH_FLAGS: frozenset[str] = frozenset({
    "-m",
    "--model",
    "--lora",
    "--api-key-file",
    "--api-key",
    "--host",
    "--port",
    "engine_exe",
    "model_path",
    "lora_path",
    "api_key_file",
    "host",
    "port",
})

_CASE_SENSITIVE_FLAGS: frozenset[str] = frozenset({
    "-ot",
    "--override-tensor",
    "--reasoning-budget-message",
})

_FLAG_TO_FINGERPRINT_KEY: dict[str, str] = {
    "-c": "ctx",
    "--ctx-size": "ctx",
    "-ub": "ub",
    "--ubatch-size": "ub",
    "-t": "t",
    "--threads": "t",
    "-cram": "cram",
    "--cache-ram": "cram",
    "-ctxcp": "ctxcp",
    "--ctx-checkpoints": "ctxcp",
    "-cms": "cms",
    "--checkpoint-min-step": "cms",
    "-ctk": "ctk",
    "--cache-type-k": "ctk",
    "-ctv": "ctv",
    "--cache-type-v": "ctv",
    "-ngl": "ngl",
    "--n-gpu-layers": "ngl",
    "--fit": "fit",
    "--n-cpu-moe": "n_cpu_moe",
    "--reasoning-budget": "reasoning_budget",
    "--reasoning-format": "reasoning_format",
    "--temp": "temperature",
    "--temperature": "temperature",
    "--top-k": "top_k",
    "--top-p": "top_p",
    "--min-p": "min_p",
    "--repeat-penalty": "repeat_penalty",
}

_FINGERPRINT_KEYS: tuple[str, ...] = (
    "ctx",
    "ub",
    "t",
    "cram",
    "ctxcp",
    "cms",
    "ctk",
    "ctv",
    "ngl",
    "fit",
    "cpu_moe",
    "n_cpu_moe",
    "reasoning_budget",
    "reasoning_preserve",
    "reasoning_format",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
)


def status_exit_code(status: str) -> int:
    """Return canonical exit code for a gate/run status (only PASS exits 0)."""
    if status not in STATUS_EXIT_CODES:
        raise ValueError(f"Invalid status {status!r}. Expected one of: {', '.join(STATUS_EXIT_CODES)}.")
    return STATUS_EXIT_CODES[status]


def na_value(reason: str) -> dict[str, str]:
    """Encode an unavailable value strictly per Law 5 (`{\"value\": \"N/A\", \"reason\": ...}`)."""
    clean = (reason or "").strip()
    if not clean:
        raise ValueError("Missing value reason must be a non-empty string.")
    return {"value": "N/A", "reason": clean}


def normalize_url_safe(url: str) -> str:
    """Validate http(s) URL and strip trailing slashes plus one trailing `/v1` segment.

    Delegates to `server.adapters.normalize_base_url` when available.
    """
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid backend URL {url!r}: expected http:// or https:// URL with host.")
    try:
        from server import adapters as _adapters

        fn = getattr(_adapters, "normalize_base_url", None)
        if callable(fn):
            return str(fn(raw))
    except ImportError:
        pass
    cleaned = raw.rstrip("/")
    parsed_c = urlparse(cleaned)
    path = parsed_c.path.rstrip("/")
    if path.endswith("/v1"):
        new_path = path[:-3].rstrip("/")
        return parsed_c._replace(path=new_path).geturl().rstrip("/")
    return cleaned


def _coerce_scalar(raw: Any, *, case_sensitive: bool = False) -> Any:
    if isinstance(raw, (bool, int, float)) or raw is None:
        return raw
    s = str(raw).strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return s if case_sensitive else s.lower()


def normalize_engine_args(cmd_or_dict: list[str] | dict[str, Any] | None) -> dict[str, Any]:
    """Normalize llama-server argv list or flag dict into a deterministic sorted-key dict.

    Strips executable path, `-m`/`--model`, `--lora` path, `--api-key-file`, `--host`, and `--port`.
    """
    if not cmd_or_dict:
        return {}
    if isinstance(cmd_or_dict, dict):
        out: dict[str, Any] = {}
        for k, v in cmd_or_dict.items():
            key = str(k).strip()
            if key in _EXCLUDED_HASH_FLAGS:
                continue
            out[key] = _coerce_scalar(v, case_sensitive=(key in _CASE_SENSITIVE_FLAGS))
        return out

    tokens = list(cmd_or_dict)
    idx = 1 if (tokens and not str(tokens[0]).startswith("-")) else 0
    out = {}
    while idx < len(tokens):
        tok = str(tokens[idx]).strip()
        if not tok.startswith("-"):
            idx += 1
            continue
        if "=" in tok and tok.startswith("--"):
            flag, raw_val = tok.split("=", 1)
            if flag not in _EXCLUDED_HASH_FLAGS:
                out[flag] = _coerce_scalar(raw_val, case_sensitive=(flag in _CASE_SENSITIVE_FLAGS))
            idx += 1
            continue
        next_is_value = (idx + 1 < len(tokens)) and not str(tokens[idx + 1]).startswith("-")
        if next_is_value:
            val = tokens[idx + 1]
            if tok not in _EXCLUDED_HASH_FLAGS:
                out[tok] = _coerce_scalar(val, case_sensitive=(tok in _CASE_SENSITIVE_FLAGS))
            idx += 2
        else:
            if tok not in _EXCLUDED_HASH_FLAGS:
                out[tok] = True
            idx += 1
    return out


def default_request_defaults(profile: "EngineProfile") -> dict[str, Any]:
    """Derive canonical request defaults from an `EngineProfile`."""
    return {
        "temperature": float(profile.temp),
        "top_k": int(profile.top_k),
        "top_p": float(profile.top_p),
        "min_p": float(profile.min_p),
        "repeat_penalty": float(profile.repeat_penalty),
        "reasoning_budget": int(profile.reasoning_budget),
        "reasoning_format": str(profile.reasoning_format).lower(),
        "code_max_tokens": int(profile.reasoning_budget) + 1024,
    }


def default_backend_flags(
    *,
    allow_compaction: bool = False,
    allow_nonstream_retry: bool = False,
    context_limit_override: int | None = None,
    lora_enabled: bool = False,
    request_timeout_s: float = 600.0,
) -> dict[str, Any]:
    return {
        "allow_compaction": bool(allow_compaction),
        "allow_nonstream_retry": bool(allow_nonstream_retry),
        "context_limit_override": int(context_limit_override) if context_limit_override is not None else None,
        "lora_enabled": bool(lora_enabled),
        "request_timeout_s": float(request_timeout_s),
    }


def build_canonical_config_payload(
    *,
    backend_type: str = "llamacpp",
    engine_args: list[str] | dict[str, Any] | None = None,
    request_defaults: dict[str, Any] | None = None,
    backend_flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the exact canonical dict hashed by `leanllm.freeze.compute_config_hash`."""
    norm_args = normalize_engine_args(engine_args)
    norm_req = dict(request_defaults or {})
    norm_flags = dict(default_backend_flags())
    if backend_flags:
        norm_flags.update(backend_flags)
    return {
        "backend_type": (backend_type or "llamacpp").strip().lower(),
        "engine_args": norm_args,
        "request_defaults": norm_req,
        "backend_flags": norm_flags,
    }


def parse_engine_fingerprint(
    cmd: list[str],
    *,
    props: dict[str, Any] | None = None,
    request_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read back actual launched engine settings from argv (and cross-check `/props`).

    Never hardcodes `0` for absent flags; missing values use `na_value(...)`.
    """
    norm = normalize_engine_args(cmd)
    missing_reason = "flag not present in argv or /props"
    fp: dict[str, Any] = {k: na_value(missing_reason) for k in _FINGERPRINT_KEYS}

    for flag, val in norm.items():
        if flag in _FLAG_TO_FINGERPRINT_KEY:
            fp[_FLAG_TO_FINGERPRINT_KEY[flag]] = val
        elif flag == "--cpu-moe":
            fp["cpu_moe"] = True
        elif flag == "--reasoning-preserve":
            fp["reasoning_preserve"] = True
        elif flag == "--no-reasoning-preserve":
            fp["reasoning_preserve"] = False

    if "--n-cpu-moe" in norm and "--cpu-moe" not in norm:
        fp["cpu_moe"] = False

    if request_defaults:
        for rk in ("temperature", "top_k", "top_p", "min_p", "repeat_penalty", "reasoning_budget", "reasoning_format"):
            if isinstance(fp.get(rk), dict) and rk in request_defaults:
                fp[rk] = request_defaults[rk]

    mismatches: dict[str, dict[str, Any]] = {}
    if isinstance(props, dict):
        dgs = props.get("default_generation_settings")
        props_ctx = dgs.get("n_ctx") if isinstance(dgs, dict) else None
        if isinstance(props_ctx, int):
            if isinstance(fp["ctx"], int) and fp["ctx"] != props_ctx:
                mismatches["ctx"] = {"argv": fp["ctx"], "props": props_ctx}
            elif isinstance(fp["ctx"], dict):
                fp["ctx"] = props_ctx
        if isinstance(props.get("total_slots"), int):
            fp["total_slots"] = props["total_slots"]

    fp["props_mismatch"] = len(mismatches) > 0
    fp["props_mismatches"] = mismatches
    return fp


@dataclass(frozen=True)
class EngineProfile:
    name: str
    description: str
    fit: str = "off"
    ngl: int = 99
    n_cpu_moe: int | None = None
    cpu_moe: bool = True
    tensor_override: str = "per_layer_token_embd=CPU"
    ctx_size: int = 32768
    parallel: int = 1
    ubatch_size: int = 2048
    threads: int = 4
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    cache_ram: int = 512
    ctx_checkpoints: int = 8
    checkpoint_min_step: int | None = None
    reasoning_budget: int = 256
    reasoning_budget_message: str = "Budget reached, answering now."
    reasoning_preserve: bool = False
    reasoning_format: str = "deepseek"
    temp: float = 0.35
    top_k: int = 20
    top_p: float = 0.9
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    load_mode: str = "mmap"
    lazy_mode: str = "on"
    flash_attn: str = "on"

    def to_llama_server_args(
        self,
        *,
        model_path: str,
        engine_exe: str = "llama-server",
        lora_path: str | None = None,
        api_key_file: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> list[str]:
        """Build explicit, reproducible llama-server CLI arguments."""
        args = [
            engine_exe,
            "-m", model_path,
        ]
        if lora_path:
            args.extend(["--lora", lora_path])
        args.extend([
            "--fit", self.fit,
            "-ngl", str(self.ngl),
        ])
        if self.n_cpu_moe is not None:
            args.extend(["--n-cpu-moe", str(self.n_cpu_moe)])
        elif self.cpu_moe:
            args.append("--cpu-moe")
        if self.tensor_override:
            args.extend(["-ot", self.tensor_override])
        args.extend([
            "--load-mode", self.load_mode,
            "--lazy-mode", self.lazy_mode,
            "-fa", self.flash_attn,
            "-c", str(self.ctx_size),
            "-np", str(self.parallel),
            "-ub", str(self.ubatch_size),
            "-t", str(self.threads),
            "-ctk", self.cache_type_k,
            "-ctv", self.cache_type_v,
            "-cram", str(self.cache_ram),
            "-ctxcp", str(self.ctx_checkpoints),
        ])
        if self.checkpoint_min_step is not None:
            args.extend(["-cms", str(self.checkpoint_min_step)])
        args.extend([
            "--reasoning-budget", str(self.reasoning_budget),
            "--reasoning-budget-message", self.reasoning_budget_message,
            "--reasoning-preserve" if self.reasoning_preserve else "--no-reasoning-preserve",
            "--reasoning-format", self.reasoning_format,
            "--temp", str(self.temp),
            "--top-k", str(self.top_k),
            "--top-p", str(self.top_p),
            "--min-p", str(self.min_p),
            "--repeat-penalty", str(self.repeat_penalty),
            "--jinja",
            "--metrics",
            "--host", host,
            "--port", str(port),
        ])
        if api_key_file:
            args.extend(["--api-key-file", api_key_file])
        return args

    def fingerprint(self) -> dict[str, Any]:
        return asdict(self)


PROFILE_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(EngineProfile))

PROFILES: dict[str, EngineProfile] = {
    "loq-6gb": EngineProfile(
        name="loq-6gb",
        description="Lenovo LOQ RTX 3050 6 GB VRAM + 24 GB DDR5 RAM + Ryzen 5 7235HS (4C/8T), Qwen4-35B-A3B 32K",
    ),
}


def default_local_config_paths() -> tuple[Path, ...]:
    """Return local config search order: cwd, state dir (LEANLLM_HOME / ~/.leanllm), repo root."""
    env_home = os.environ.get("LEANLLM_HOME", "").strip()
    state_dir = Path(env_home).expanduser() if env_home else (Path.home() / ".leanllm")
    raw = (
        Path.cwd() / "configs" / "local.json",
        state_dir / "local.json",
        REPO_ROOT / "configs" / "local.json",
    )
    out: list[Path] = []
    seen: set[str] = set()
    for p in raw:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return tuple(out)


def load_local_config(path: str | Path | None = None, *, warn_ignored: bool = True) -> dict[str, Any]:
    """Load uncommitted local machine config (strictly local paths only)."""
    candidates = [Path(path)] if path else list(default_local_config_paths())
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                if warn_ignored:
                    print(f"[WARN] Failed to parse local config {p}: {type(exc).__name__}", file=sys.stderr)
                return {}
            if not isinstance(data, dict):
                return {}
            filtered: dict[str, Any] = {}
            ignored: list[str] = []
            for k, v in data.items():
                if k in LOCAL_ONLY_KEYS:
                    filtered[k] = v
                else:
                    ignored.append(k)
            if ignored and warn_ignored:
                print(
                    f"[WARN] Ignoring non-local tuning key(s) in {p}: {', '.join(sorted(ignored))}. "
                    "Use frozen_v010.json or explicit CLI flags instead.",
                    file=sys.stderr,
                )
            return filtered
    return {}


def get_profile(name: str) -> EngineProfile:
    key = (name or "loq-6gb").strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}. Available: {', '.join(sorted(PROFILES))}")
    return PROFILES[key]


def load_frozen_profile(path: str | Path) -> tuple[EngineProfile, dict[str, Any]]:
    """Load and self-verify a `configs/frozen_v010.json` manifest."""
    from leanllm.freeze import compute_config_hash

    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("profile"), dict):
        raise ValueError(f"Invalid frozen config manifest at {p}: missing 'profile' object.")
    prof_raw = raw["profile"]
    prof_kwargs = {k: v for k, v in prof_raw.items() if k in PROFILE_FIELD_NAMES}
    prof_kwargs.setdefault("name", "loq-6gb")
    prof_kwargs.setdefault("description", "LeanLLM v0.1.0 frozen profile")
    profile = EngineProfile(**prof_kwargs)

    req_defaults = raw.get("request_defaults")
    if not isinstance(req_defaults, dict):
        req_defaults = default_request_defaults(profile)
    be_flags = raw.get("backend_flags")
    if not isinstance(be_flags, dict):
        be_flags = default_backend_flags()

    canonical = build_canonical_config_payload(
        backend_type="llamacpp",
        engine_args=profile.to_llama_server_args(model_path="model.gguf"),
        request_defaults=req_defaults,
        backend_flags=be_flags,
    )
    computed_hash = compute_config_hash(canonical)
    recorded_hash = raw.get("config_hash")
    if recorded_hash and recorded_hash != computed_hash:
        raise ValueError(
            f"Frozen config integrity check failed for {p}: "
            f"recorded config_hash={recorded_hash!r} != computed={computed_hash!r}."
        )
    return profile, {
        **raw,
        "request_defaults": req_defaults,
        "backend_flags": be_flags,
        "config_hash": computed_hash,
    }
