"""Shared contract helpers for LeanLLM harness scripts (W2).

Aligns with docs/swarm/CONTRACTS_GATEWAY.md and docs/swarm/CONTRACTS_RUNTIME.md:
  - Strict status enum: PASS=0, FAIL=1, INCOMPLETE=2, UNTESTED=3, BLOCKED=4
  - Missing values: {"value": "N/A", "reason": "..."} (never 0, never guessed)
  - Canonical config_hash (16-hex prefix + full 64-hex SHA-256)
  - Engine fingerprint readback from actual argv + /props cross-check
  - Fail-hard Phase 2 experiment validation (4 required files, >=3 pairs, no null/"N/A")
  - gate-evidence-v1 and run-record-v1 builders with SHA-256 + byte counts
  - Safe port-free check and create_time-verified targeted process cleanup

Prefers canonical implementations in leanllm.config / leanllm.freeze when available,
falling back to identical contract-spec logic when running against older base branches.
"""

from __future__ import annotations

import hashlib
import inspect
import ipaddress
import json
import math
import os
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent

STATUS_EXIT_CODES: dict[str, int] = {
    "PASS": 0,
    "FAIL": 1,
    "INCOMPLETE": 2,
    "UNTESTED": 3,
    "BLOCKED": 4,
}

REQUIRED_EXPERIMENT_SPECS: tuple[tuple[str, str], ...] = (
    ("t1_cram", "phase2_t1_cram.json"),
    ("t2_preserve", "phase2_t2_preserve.json"),
    ("t3_budget", "phase2_t3_budget.json"),
    ("t4_sampling", "phase2_t4_sampling.json"),
)

REQUIRED_EXPERIMENT_SUMMARY_KEYS: tuple[str, ...] = (
    "median_ttft_p95_ms",
    "median_mean_cache_n",
    "vram_peak_max_mb",
    "code_passed_total",
    "tool_parsed_total",
)

STRIPPED_ENGINE_FLAGS = frozenset({"-m", "--model", "--lora", "--api-key-file", "--host", "--port"})
CASE_SENSITIVE_ENGINE_FLAGS = frozenset({"-ot", "--tensor-override", "--reasoning-budget-message"})
BOOLEAN_ENGINE_FLAGS = frozenset({
    "--cpu-moe",
    "--jinja",
    "--metrics",
    "--reasoning-preserve",
    "--no-reasoning-preserve",
})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def status_exit_code(status: str) -> int:
    """Return strict Law 3 exit code; ONLY 'PASS' returns 0."""
    try:
        from leanllm.config import status_exit_code as _rt_exit_code  # type: ignore[attr-defined]

        return int(_rt_exit_code(status))
    except (ImportError, AttributeError):
        pass
    key = str(status)
    if key not in STATUS_EXIT_CODES:
        raise ValueError(f"Invalid status {status!r}; expected one of {sorted(STATUS_EXIT_CODES)}")
    return STATUS_EXIT_CODES[key]


def na_value(reason: str) -> dict[str, str]:
    """Encode an unavailable metric per Law 5."""
    clean = str(reason or "").strip()
    if not clean:
        raise ValueError("na_value requires a non-empty reason")
    try:
        from leanllm.config import na_value as _rt_na  # type: ignore[attr-defined]

        return dict(_rt_na(clean))
    except (ImportError, AttributeError):
        return {"value": "N/A", "reason": clean}


def is_na(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().upper() == "N/A":
        return True
    if isinstance(value, dict) and str(value.get("value", "")).strip().upper() == "N/A":
        return True
    return False


def git_short_sha(repo_root: Path | None = None) -> str:
    root = repo_root or REPO_ROOT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "N/A"
    except Exception:
        return "N/A"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_display_path(path: Path, *, repo_root: Path | None = None) -> str:
    """Return a repo-relative path when possible, else basename (never leaks user profile paths)."""
    root = (repo_root or REPO_ROOT).resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.name


def file_sha256_entry(path: str | Path, *, repo_root: Path | None = None) -> dict[str, Any]:
    p = Path(path)
    return {
        "path": safe_display_path(p, repo_root=repo_root),
        "sha256": sha256_file(p),
        "bytes": int(p.stat().st_size),
    }


def _coerce_num(raw: str) -> int | float | str:
    s = raw.strip()
    try:
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        return s


def _normalize_argv_to_dict(cmd: list[str] | dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Parse llama-server argv list into normalized semantic engine_args dict + lora_enabled."""
    if isinstance(cmd, dict):
        lora_enabled = bool(cmd.get("--lora") or cmd.get("lora_path"))
        out: dict[str, Any] = {}
        for k, v in cmd.items():
            if k in STRIPPED_ENGINE_FLAGS or k in {"name", "description", "engine_exe", "lora_path", "model_path"}:
                continue
            if v is None:
                continue
            if isinstance(v, str) and k not in CASE_SENSITIVE_ENGINE_FLAGS:
                out[k] = v.lower()
            else:
                out[k] = v
        return out, lora_enabled

    args = list(cmd[1:]) if cmd and not str(cmd[0]).startswith("-") else list(cmd)
    out = {}
    lora_enabled = False
    i = 0
    while i < len(args):
        tok = str(args[i])
        if not tok.startswith("-"):
            i += 1
            continue
        if tok == "--lora":
            lora_enabled = True
            i += 2
            continue
        if tok in STRIPPED_ENGINE_FLAGS:
            i += 2
            continue
        if tok in BOOLEAN_ENGINE_FLAGS:
            out[tok] = True
            i += 1
            continue
        if i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
            raw_val = str(args[i + 1])
            val = _coerce_num(raw_val)
            if isinstance(val, str) and tok not in CASE_SENSITIVE_ENGINE_FLAGS:
                val = val.lower()
            out[tok] = val
            i += 2
        else:
            out[tok] = True
            i += 1
    return out, lora_enabled


def profile_to_request_defaults(profile_dict: dict[str, Any]) -> dict[str, Any]:
    budget = int(profile_dict.get("reasoning_budget", 256))
    return {
        "temperature": float(profile_dict.get("temp", 0.35)),
        "top_k": int(profile_dict.get("top_k", 20)),
        "top_p": float(profile_dict.get("top_p", 0.9)),
        "min_p": float(profile_dict.get("min_p", 0.0)),
        "repeat_penalty": float(profile_dict.get("repeat_penalty", 1.0)),
        "reasoning_budget": budget,
        "reasoning_format": str(profile_dict.get("reasoning_format", "deepseek")).lower(),
        "code_max_tokens": budget + 1024,
    }


def _profile_dict_to_engine_args(profile_dict: dict[str, Any]) -> dict[str, Any]:
    ea: dict[str, Any] = {
        "--fit": str(profile_dict.get("fit", "off")).lower(),
        "-ngl": int(profile_dict.get("ngl", 99)),
        "--load-mode": str(profile_dict.get("load_mode", "mmap")).lower(),
        "--lazy-mode": str(profile_dict.get("lazy_mode", "on")).lower(),
        "-fa": str(profile_dict.get("flash_attn", "on")).lower(),
        "-c": int(profile_dict.get("ctx_size", 32768)),
        "-np": int(profile_dict.get("parallel", 1)),
        "-ub": int(profile_dict.get("ubatch_size", 2048)),
        "-t": int(profile_dict.get("threads", 4)),
        "-ctk": str(profile_dict.get("cache_type_k", "q8_0")).lower(),
        "-ctv": str(profile_dict.get("cache_type_v", "q8_0")).lower(),
        "-cram": int(profile_dict.get("cache_ram", 512)),
        "-ctxcp": int(profile_dict.get("ctx_checkpoints", 8)),
        "--reasoning-budget": int(profile_dict.get("reasoning_budget", 256)),
        "--reasoning-budget-message": str(profile_dict.get("reasoning_budget_message", "Budget reached, answering now.")),
        "--reasoning-format": str(profile_dict.get("reasoning_format", "deepseek")).lower(),
        "--temp": float(profile_dict.get("temp", 0.35)),
        "--top-k": int(profile_dict.get("top_k", 20)),
        "--top-p": float(profile_dict.get("top_p", 0.9)),
        "--min-p": float(profile_dict.get("min_p", 0.0)),
        "--repeat-penalty": float(profile_dict.get("repeat_penalty", 1.0)),
        "--jinja": True,
        "--metrics": True,
    }
    if profile_dict.get("n_cpu_moe") is not None:
        ea["--n-cpu-moe"] = int(profile_dict["n_cpu_moe"])
    elif profile_dict.get("cpu_moe", True):
        ea["--cpu-moe"] = True
    if profile_dict.get("tensor_override"):
        ea["-ot"] = str(profile_dict["tensor_override"])
    if profile_dict.get("checkpoint_min_step") is not None:
        ea["-cms"] = int(profile_dict["checkpoint_min_step"])
    if profile_dict.get("reasoning_preserve"):
        ea["--reasoning-preserve"] = True
    else:
        ea["--no-reasoning-preserve"] = True
    return ea


def canonical_config_hash(effective_config: dict[str, Any]) -> tuple[str, str]:
    """Return (16-hex prefix, full 64-hex SHA-256) matching CONTRACTS_RUNTIME.md §2.2."""
    norm_cfg = effective_config
    if "engine_args" in effective_config and isinstance(effective_config.get("engine_args"), (list, tuple)):
        cmd_has_lora = _cmd_has_lora(effective_config["engine_args"])
        raw_bf = dict(effective_config.get("backend_flags") or {})
        if "lora_enabled" in raw_bf and isinstance(raw_bf["lora_enabled"], bool):
            if raw_bf["lora_enabled"] != cmd_has_lora:
                raise ValueError(
                    f"backend_flags['lora_enabled']={raw_bf['lora_enabled']} disagrees with engine argv --lora presence ({cmd_has_lora})"
                )
        else:
            raw_bf["lora_enabled"] = cmd_has_lora
            norm_cfg = {**effective_config, "backend_flags": raw_bf}

    try:
        from leanllm.freeze import compute_config_hash_full as _rt_hash_full  # type: ignore[attr-defined]

        full = str(_rt_hash_full(norm_cfg))
        return full[:16], full
    except (ImportError, AttributeError):
        pass

    if "engine_args" in norm_cfg or "backend_type" in norm_cfg:
        backend_type = str(norm_cfg.get("backend_type") or "llamacpp")
        raw_ea = norm_cfg.get("engine_args") or {}
        engine_args, lora_from_argv = _normalize_argv_to_dict(raw_ea)
        req_defaults = dict(norm_cfg.get("request_defaults") or {})
        raw_bf = dict(norm_cfg.get("backend_flags") or {})
        backend_flags = {
            "allow_compaction": bool(raw_bf.get("allow_compaction", False)),
            "allow_nonstream_retry": bool(raw_bf.get("allow_nonstream_retry", False)),
            "context_limit_override": raw_bf.get("context_limit_override"),
            "lora_enabled": bool(raw_bf.get("lora_enabled", lora_from_argv)),
            "request_timeout_s": float(raw_bf.get("request_timeout_s", 600.0)),
        }
    else:
        backend_type = "llamacpp"
        engine_args = _profile_dict_to_engine_args(norm_cfg)
        req_defaults = profile_to_request_defaults(norm_cfg)
        backend_flags = {
            "allow_compaction": False,
            "allow_nonstream_retry": False,
            "context_limit_override": None,
            "lora_enabled": False,
            "request_timeout_s": 600.0,
        }

    canonical_obj = {
        "backend_flags": backend_flags,
        "backend_type": backend_type,
        "engine_args": engine_args,
        "request_defaults": req_defaults,
    }
    blob = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    full = hashlib.sha256(blob).hexdigest()
    return full[:16], full


def _cmd_has_lora(cmd: list[str] | tuple[Any, ...]) -> bool:
    return any(str(tok) == "--lora" or str(tok).startswith("--lora=") for tok in cmd)


def parse_engine_fingerprint_compat(
    cmd: list[str],
    *,
    props: dict[str, Any] | None = None,
    request_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read actual flags from launched argv (never hardcoded defaults or 0) + cross-check /props."""
    lora_enabled = _cmd_has_lora(cmd)
    try:
        from leanllm.config import parse_engine_fingerprint as _rt_fp  # type: ignore[attr-defined]

        fp = dict(_rt_fp(cmd, props=props, request_defaults=request_defaults))
        if not isinstance(fp.get("lora_enabled"), bool):
            fp["lora_enabled"] = lora_enabled
        return fp
    except (ImportError, AttributeError):
        pass

    ea, lora_enabled = _normalize_argv_to_dict(cmd)
    missing = lambda: na_value("flag not present in argv or /props")

    def _get_flag(flag: str) -> Any:
        return ea[flag] if flag in ea else missing()

    props_d = props if isinstance(props, dict) else {}
    dgs = props_d.get("default_generation_settings") if isinstance(props_d.get("default_generation_settings"), dict) else {}
    props_n_ctx = dgs.get("n_ctx") if isinstance(dgs.get("n_ctx"), int) else None
    props_slots = props_d.get("total_slots") if isinstance(props_d.get("total_slots"), int) else None

    ctx_val = ea.get("-c") if "-c" in ea else (props_n_ctx if props_n_ctx is not None else missing())
    np_val = ea.get("-np") if "-np" in ea else (props_slots if props_slots is not None else missing())

    preserve_val: Any
    if "--reasoning-preserve" in ea:
        preserve_val = True
    elif "--no-reasoning-preserve" in ea:
        preserve_val = False
    else:
        preserve_val = missing()

    cpu_moe_val: Any
    if "--cpu-moe" in ea:
        cpu_moe_val = True
    elif "--n-cpu-moe" in ea:
        cpu_moe_val = False
    else:
        cpu_moe_val = missing()

    mismatches: list[str] = []
    if props_n_ctx is not None and "-c" in ea and int(ea["-c"]) != props_n_ctx:
        mismatches.append(f"n_ctx mismatch: argv -c={ea['-c']} != /props n_ctx={props_n_ctx}")
    if props_slots is not None and "-np" in ea and int(ea["-np"]) != props_slots:
        mismatches.append(f"total_slots mismatch: argv -np={ea['-np']} != /props total_slots={props_slots}")

    rd = request_defaults or {}
    return {
        "ctx": ctx_val,
        "slots": np_val,
        "ub": _get_flag("-ub"),
        "t": _get_flag("-t"),
        "cram": _get_flag("-cram"),
        "ctxcp": _get_flag("-ctxcp"),
        "cms": _get_flag("-cms"),
        "ctk": _get_flag("-ctk"),
        "ctv": _get_flag("-ctv"),
        "ngl": _get_flag("-ngl"),
        "fit": _get_flag("--fit"),
        "fa": _get_flag("-fa"),
        "load_mode": _get_flag("--load-mode"),
        "lazy_mode": _get_flag("--lazy-mode"),
        "cpu_moe": cpu_moe_val,
        "n_cpu_moe": _get_flag("--n-cpu-moe"),
        "lora_enabled": lora_enabled,
        "reasoning_budget": _get_flag("--reasoning-budget"),
        "reasoning_preserve": preserve_val,
        "reasoning_format": _get_flag("--reasoning-format"),
        "temperature": ea["--temp"] if "--temp" in ea else (rd["temperature"] if "temperature" in rd else missing()),
        "top_k": ea["--top-k"] if "--top-k" in ea else (rd["top_k"] if "top_k" in rd else missing()),
        "top_p": ea["--top-p"] if "--top-p" in ea else (rd["top_p"] if "top_p" in rd else missing()),
        "min_p": ea["--min-p"] if "--min-p" in ea else (rd["min_p"] if "min_p" in rd else missing()),
        "repeat_penalty": ea["--repeat-penalty"] if "--repeat-penalty" in ea else (rd["repeat_penalty"] if "repeat_penalty" in rd else missing()),
        "props_checked": bool(props_d),
        "props_mismatch": bool(mismatches),
        "props_mismatches": mismatches,
    }


def _validate_experiment_payload(exp_key: str, filename: str, data: Any, *, min_pairs: int = 3) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{filename}: top-level JSON must be an object")
    pairs = data.get("pairs")
    if not isinstance(pairs, int) or isinstance(pairs, bool) or pairs < min_pairs:
        raise ValueError(f"{filename}: requires integer pairs >= {min_pairs}, got {pairs!r}")
    if not data.get("timestamp_utc"):
        raise ValueError(f"{filename}: missing timestamp_utc")
    for arm_name in ("arm_a", "arm_b"):
        arm = data.get(arm_name)
        if not isinstance(arm, dict) or not isinstance(arm.get("summary"), dict):
            raise ValueError(f"{filename}: missing {arm_name}.summary")
        summary = arm["summary"]
        for key in REQUIRED_EXPERIMENT_SUMMARY_KEYS:
            if key not in summary:
                raise ValueError(f"{filename}: {arm_name}.summary missing required key {key!r}")
            val = summary[key]
            if is_na(val) or not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError(f"{filename}: {arm_name}.summary[{key!r}] must be numeric (got {val!r})")


def load_required_experiments_compat(
    log_dir: str | Path,
    *,
    min_pairs: int = 3,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Fail-hard loader for the 4 required Phase 2 experiment files."""
    try:
        from leanllm.freeze import load_required_experiments as _rt_load  # type: ignore[attr-defined]

        return _rt_load(log_dir, min_pairs=min_pairs)
    except (ImportError, AttributeError):
        pass

    ld = Path(log_dir)
    exps: dict[str, dict[str, Any]] = {}
    meta: dict[str, dict[str, Any]] = {}
    for exp_key, filename in REQUIRED_EXPERIMENT_SPECS:
        p = ld / filename
        if not p.is_file():
            raise FileNotFoundError(f"Missing required experiment file: {filename} (in {ld.name})")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON in {filename}: {exc}") from exc
        _validate_experiment_payload(exp_key, filename, data, min_pairs=min_pairs)
        exps[exp_key] = data
        meta[exp_key] = {
            "file": filename,
            "sha256": sha256_file(p),
            "pairs": int(data["pairs"]),
            "timestamp_utc": str(data["timestamp_utc"]),
        }
    return exps, meta


def decide_phase2_winners_compat(exps: dict[str, dict[str, Any]]) -> tuple[Any, list[dict[str, Any]]]:
    from leanllm.freeze import decide_phase2_winners

    sig = inspect.signature(decide_phase2_winners)
    kwargs: dict[str, Any] = {
        "t1_cram": exps["t1_cram"],
        "t2_preserve": exps["t2_preserve"],
        "t3_budget": exps["t3_budget"],
        "t4_sampling": exps["t4_sampling"],
    }
    if "require_all" in sig.parameters:
        kwargs["require_all"] = True
    return decide_phase2_winners(**kwargs)


def _extract_lora_signals_from_experiment(exp_key: str, data: dict[str, Any]) -> list[tuple[str, bool]]:
    signals: list[tuple[str, bool]] = []
    bf = data.get("backend_flags")
    if isinstance(bf, dict) and isinstance(bf.get("lora_enabled"), bool):
        signals.append((f"{exp_key}.backend_flags.lora_enabled", bf["lora_enabled"]))
    fp = data.get("fingerprint")
    if isinstance(fp, dict) and isinstance(fp.get("lora_enabled"), bool):
        signals.append((f"{exp_key}.fingerprint.lora_enabled", fp["lora_enabled"]))
    if isinstance(data.get("engine_cmd"), list):
        signals.append((f"{exp_key}.engine_cmd", _cmd_has_lora(data["engine_cmd"])))
    for arm_name in ("arm_a", "arm_b"):
        arm = data.get(arm_name)
        if not isinstance(arm, dict):
            continue
        abf = arm.get("backend_flags")
        if isinstance(abf, dict) and isinstance(abf.get("lora_enabled"), bool):
            signals.append((f"{exp_key}.{arm_name}.backend_flags.lora_enabled", abf["lora_enabled"]))
        afp = arm.get("fingerprint")
        if isinstance(afp, dict) and isinstance(afp.get("lora_enabled"), bool):
            signals.append((f"{exp_key}.{arm_name}.fingerprint.lora_enabled", afp["lora_enabled"]))
        if isinstance(arm.get("engine_cmd"), list):
            signals.append((f"{exp_key}.{arm_name}.engine_cmd", _cmd_has_lora(arm["engine_cmd"])))
    return signals


def derive_experiments_backend_flags(
    exps: dict[str, dict[str, Any]],
    *,
    explicit_lora_enabled: bool | None = None,
) -> dict[str, Any]:
    """Derive canonical backend_flags strictly from experiment metadata; never assume lora_enabled=False."""
    all_signals: list[tuple[str, bool]] = []
    for exp_key, _filename in REQUIRED_EXPERIMENT_SPECS:
        data = exps.get(exp_key)
        if not isinstance(data, dict):
            raise ValueError(f"Missing experiment payload for {exp_key}")
        all_signals.extend(_extract_lora_signals_from_experiment(exp_key, data))

    observed_values = {val for _src, val in all_signals}
    if len(observed_values) > 1:
        detail = ", ".join(f"{src}={val}" for src, val in all_signals)
        raise ValueError(f"Experiments disagree on lora_enabled: {detail}")

    if len(observed_values) == 1:
        derived_lora = next(iter(observed_values))
        if explicit_lora_enabled is not None and explicit_lora_enabled != derived_lora:
            raise ValueError(
                f"CLI lora_enabled={explicit_lora_enabled} conflicts with experiment metadata lora_enabled={derived_lora}"
            )
        lora_enabled = derived_lora
    else:
        if explicit_lora_enabled is None:
            raise ValueError(
                "Experiment files do not record lora_enabled; re-run tuning or pass --lora-enabled / --no-lora-enabled explicitly."
            )
        lora_enabled = bool(explicit_lora_enabled)

    return {
        "allow_compaction": False,
        "allow_nonstream_retry": False,
        "context_limit_override": None,
        "lora_enabled": lora_enabled,
        "request_timeout_s": 600.0,
    }


def build_frozen_manifest_compat(
    profile: Any,
    decisions: list[dict[str, Any]],
    *,
    commit_sha: str,
    experiments: dict[str, dict[str, Any]],
    request_defaults: dict[str, Any] | None = None,
    backend_flags: dict[str, Any] | None = None,
    engine_pin_path: Path | None = None,
) -> dict[str, Any]:
    from leanllm.freeze import build_frozen_manifest

    if not isinstance(backend_flags, dict) or not isinstance(backend_flags.get("lora_enabled"), bool):
        raise ValueError("build_frozen_manifest_compat requires explicit backend_flags with bool 'lora_enabled'")

    prof_dict = profile.fingerprint()
    req_d = dict(request_defaults or profile_to_request_defaults(prof_dict))
    bf_d = dict(backend_flags)
    pin_path = engine_pin_path or (REPO_ROOT / "configs" / "engine_pin.json")
    pin_sha = sha256_file(pin_path) if pin_path.is_file() else None

    sig = inspect.signature(build_frozen_manifest)
    if "experiments" in sig.parameters:
        kwargs: dict[str, Any] = {
            "commit_sha": commit_sha,
            "experiments": experiments,
        }
        if "request_defaults" in sig.parameters:
            kwargs["request_defaults"] = req_d
        if "backend_flags" in sig.parameters:
            kwargs["backend_flags"] = bf_d
        if "engine_pin_path" in sig.parameters:
            kwargs["engine_pin_path"] = pin_path if pin_path.is_file() else None
        return build_frozen_manifest(profile, decisions, **kwargs)

    h16, h64 = canonical_config_hash(
        {
            "backend_type": "llamacpp",
            "engine_args": _profile_dict_to_engine_args(prof_dict),
            "request_defaults": req_d,
            "backend_flags": bf_d,
        }
    )
    return {
        "schema_version": "frozen-v1",
        "version": "0.1.0",
        "frozen": True,
        "frozen_at_utc": utc_now_iso(),
        "commit": commit_sha,
        "engine_pin_sha256": pin_sha,
        "config_hash": h16,
        "config_hash_full": h64,
        "profile": prof_dict,
        "request_defaults": req_d,
        "backend_flags": bf_d,
        "experiments": experiments,
        "decisions": decisions,
        "invalidated_gates_on_change": ["G3", "G5", "G6", "G7"],
    }


def resolve_frozen_manifest(explicit_path: str | Path | None = None) -> tuple[dict[str, Any] | None, Path | None]:
    """Resolve and load configs/frozen_v010.json (or explicit path / package resource)."""
    candidates: list[Path] = []
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Frozen config not found: {p.name}")
        candidates.append(p)
    else:
        candidates.append(REPO_ROOT / "configs" / "frozen_v010.json")
        try:
            from leanllm.assets import resolve_frozen_config_path  # type: ignore[attr-defined]

            candidates.append(Path(resolve_frozen_config_path(None)))
        except Exception:
            pass

    for p in candidates:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data.get("profile") or not data.get("config_hash"):
                raise ValueError(f"Invalid frozen config manifest: {p.name}")
            return data, p
    return None, None


def build_gate_evidence(
    *,
    gate: str,
    status: str,
    command: list[str],
    started_at: str,
    ended_at: str,
    config_hash: str | dict[str, str] | None = None,
    config_hash_full: str | dict[str, str] | None = None,
    raw_files: list[dict[str, Any]] | None = None,
    negative_control: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    checks: dict[str, Any] | None = None,
    subgate: str | None = None,
    notes: str = "",
    reason: str | None = None,
    commit: str | None = None,
) -> dict[str, Any]:
    status_exit_code(status)  # validates enum
    if status != "PASS" and not (reason and str(reason).strip()):
        raise ValueError(f"Gate evidence with status={status!r} requires a non-empty reason")
    ch = config_hash if config_hash else na_value("config_hash unavailable")
    ch_full = config_hash_full if config_hash_full else na_value("config_hash_full unavailable")
    return {
        "schema_version": "gate-evidence-v1",
        "gate": gate,
        "subgate": subgate,
        "status": status,
        "commit": commit or git_short_sha(),
        "config_hash": ch,
        "config_hash_full": ch_full,
        "command": [str(x) for x in command],
        "started_at": started_at,
        "ended_at": ended_at,
        "raw_files": list(raw_files or []),
        "negative_control": negative_control,
        "metrics": dict(metrics or {}),
        "checks": dict(checks or {}),
        "notes": notes,
        "reason": reason if status != "PASS" else None,
    }


def build_run_record(
    *,
    run_id: str,
    run_type: str,
    status: str,
    config_hash: str | dict[str, str],
    config_hash_full: str | dict[str, str],
    config_source: str,
    fingerprint: dict[str, Any],
    started_at: str,
    ended_at: str,
    wall_s: float,
    raw_files: list[dict[str, Any]] | None = None,
    summary: dict[str, Any] | None = None,
    reason: str | None = None,
    extra: dict[str, Any] | None = None,
    commit: str | None = None,
) -> dict[str, Any]:
    status_exit_code(status)
    if status != "PASS" and not (reason and str(reason).strip()):
        raise ValueError(f"Run record with status={status!r} requires a non-empty reason")
    rec: dict[str, Any] = {
        "schema_version": "run-record-v1",
        "run_id": run_id,
        "run_type": run_type,
        "status": status,
        "commit": commit or git_short_sha(),
        "config_hash": config_hash,
        "config_hash_full": config_hash_full,
        "config_source": config_source,
        "fingerprint": fingerprint,
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_s": round(float(wall_s), 3),
        "raw_files": list(raw_files or []),
        "summary": dict(summary or {}),
        "reason": reason if status != "PASS" else None,
    }
    if extra:
        rec.update(extra)
    return rec


def assert_port_free(host: str, port: int, *, role: str) -> None:
    """Verify host:port is free via exclusive bind (Law 7)."""
    bind_host = host or "127.0.0.1"
    family = socket.AF_INET
    try:
        if ipaddress.ip_address(bind_host).version == 6:
            family = socket.AF_INET6
    except ValueError:
        family = socket.AF_INET

    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((bind_host, int(port)))
    except OSError as exc:
        raise RuntimeError(f"Port {port} on {bind_host} is already in use for {role}: {exc.strerror or exc}") from exc
    finally:
        sock.close()


def capture_pid_record(pid: int, *, role: str) -> dict[str, Any]:
    ct: float | None = None
    try:
        ct = float(psutil.Process(pid).create_time())
    except Exception:
        ct = None
    return {"role": role, "pid": int(pid), "create_time": ct}


def stop_tracked_process(pid: int, create_time: float | None, *, timeout_s: float = 10.0) -> bool:
    """Terminate a tracked process and its children ONLY if (pid, create_time) matches."""
    try:
        proc = psutil.Process(int(pid))
        if create_time is not None and abs(float(proc.create_time()) - float(create_time)) > 1.0:
            return False
        children = proc.children(recursive=True)
        for ch in children:
            try:
                ch.terminate()
            except psutil.Error:
                pass
        proc.terminate()
        gone, alive = psutil.wait_procs([*children, proc], timeout=timeout_s)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
        if alive:
            psutil.wait_procs(alive, timeout=5.0)
        return True
    except psutil.NoSuchProcess:
        return False
    except Exception:
        return False


def build_real_overflow_messages(
    *,
    context_limit: int = 32768,
    min_extra_tokens: int = 2048,
    pinned_fact: str = "PIN_G6=OMEGA-900",
    n_turns: int = 16,
) -> tuple[list[dict[str, Any]], int]:
    """Build real messages whose UTF-8 byte-div-4 token estimate strictly exceeds context_limit.

    Guarantees overflow under BOTH exact llama.cpp tokenization and conservative bytes/4 fallback,
    with zero synthetic x_prompt_tokens shortcuts.
    """
    target_tokens = int(context_limit) + int(min_extra_tokens)
    target_bytes = target_tokens * 4 + 2048
    per_msg_bytes = max(1024, math.ceil(target_bytes / max(2, n_turns)))

    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"You are evaluating LeanLLM context guard overflow handling. "
                f"Always preserve this exact fact: {pinned_fact}"
            ),
        },
        {
            "role": "user",
            "content": f"[PIN] Remember verbatim: {pinned_fact}. Keep this pinned across compaction.",
            "pinned": True,
        },
        {
            "role": "assistant",
            "content": f"Acknowledged pinned fact {pinned_fact}.",
        },
    ]

    unit = (
        "module_telemetry_entry: slot=01 batch=512 kv_cache=q8_0 "
        "status=nominal vram_mb=4920 commit_headroom_gb=6.4\n"
    )
    repeats = max(1, math.ceil(per_msg_bytes / len(unit)))
    filler_body = unit * repeats

    for i in range(n_turns):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({
            "role": role,
            "content": f"[history block {i:02d}]\n{filler_body}",
        })

    msgs.append({
        "role": "user",
        "content": f"State the exact value of PIN_G6 from the pinned message above.",
    })

    approx_bytes_div_4 = math.ceil(len(json.dumps(msgs).encode("utf-8")) / 4)
    return msgs, approx_bytes_div_4


def resolve_caller_gateway_token(cli_token: str | None = None, *, state_dir: Path | None = None) -> str | None:
    """Resolve caller gateway token from CLI or LEANLLM_GATEWAY_TOKEN (single canonical env var)."""
    if cli_token and cli_token.strip():
        return cli_token.strip()
    env_tok = os.environ.get("LEANLLM_GATEWAY_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if state_dir is None:
        env_home = os.environ.get("LEANLLM_HOME", "").strip()
        state_dir = Path(env_home).expanduser() if env_home else (Path.home() / ".leanllm")
    tok_file = state_dir / "gateway.token"
    if tok_file.is_file():
        try:
            raw = tok_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw
        except OSError:
            return None
    return None
