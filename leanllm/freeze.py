"""Deterministic Phase 2 tuning decision & config freeze engine for LeanLLM v0.1.0.

Enforces:
  - All 4 experiment JSON files must exist, be valid, and contain >= 3 pairs with non-null summaries.
  - Keep `-cram 0` over `512` if cache_n and all-turn TTFT P95 do not regress (>5% tolerance).
  - Keep `reasoning_preserve=True` if cache_n rises and VRAM stays under 5,600 MiB.
  - Keep `reasoning_budget=1024` over `256` if coding pass count improves without breaking 20 s P95.
  - Keep `top_k=20` model-card preset if tool parse & code pass do not drop.
  - Computes a canonical SHA-256 `config_hash` over normalized engine args + request defaults +
    backend flags; any hash mismatch automatically marks G3, G5, G6, and G7 as STALE (must rerun).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from leanllm.config import (
    PROFILE_FIELD_NAMES,
    REPO_ROOT,
    EngineProfile,
    build_canonical_config_payload,
    default_backend_flags,
    default_request_defaults,
    na_value,
)

GATES_INVALIDATED_ON_CONFIG_CHANGE = ("G3", "G5", "G6", "G7")

REQUIRED_EXPERIMENTS: tuple[str, ...] = (
    "t1_cram",
    "t2_preserve",
    "t3_budget",
    "t4_sampling",
)

_REQUIRED_SUMMARY_KEYS: dict[str, tuple[str, ...]] = {
    "t1_cram": ("median_ttft_p95_ms", "median_mean_cache_n"),
    "t2_preserve": ("median_mean_cache_n", "vram_peak_max_mb"),
    "t3_budget": ("code_passed_total", "median_ttft_p95_ms"),
    "t4_sampling": ("tool_parsed_total", "code_passed_total"),
}


def _is_valid_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _to_canonical_hash_object(config_or_profile: dict[str, Any]) -> dict[str, Any]:
    if "engine_args" in config_or_profile:
        return build_canonical_config_payload(
            backend_type=str(config_or_profile.get("backend_type") or "llamacpp"),
            engine_args=config_or_profile.get("engine_args"),
            request_defaults=config_or_profile.get("request_defaults"),
            backend_flags=config_or_profile.get("backend_flags"),
        )
    if any(k in config_or_profile for k in ("ctx_size", "ubatch_size", "cache_ram", "ctx_checkpoints", "reasoning_budget", "top_k")):
        prof_kwargs = {k: v for k, v in config_or_profile.items() if k in PROFILE_FIELD_NAMES}
        prof_kwargs.setdefault("name", "loq-6gb")
        prof_kwargs.setdefault("description", "")
        prof = EngineProfile(**prof_kwargs)
        return build_canonical_config_payload(
            backend_type="llamacpp",
            engine_args=prof.to_llama_server_args(model_path="model.gguf"),
            request_defaults=default_request_defaults(prof),
            backend_flags=default_backend_flags(),
        )
    return dict(config_or_profile)


def compute_config_hash_full(config_or_profile: dict[str, Any]) -> str:
    """Return full 64-char lowercase SHA-256 hex digest over canonical config JSON."""
    canonical_obj = _to_canonical_hash_object(config_or_profile)
    return hashlib.sha256(_canonical_json_bytes(canonical_obj)).hexdigest()


def compute_config_hash(config_or_profile: dict[str, Any]) -> str:
    """Return 16-char lowercase SHA-256 hex prefix matching v0.1.0 contracts."""
    return compute_config_hash_full(config_or_profile)[:16]


def _validate_arm_summary(exp_name: str, payload: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(payload, dict):
        raise ValueError(f"Experiment {exp_name!r} must be a JSON object.")
    arm_a = (payload.get("arm_a") or {}).get("summary")
    arm_b = (payload.get("arm_b") or {}).get("summary")
    if not isinstance(arm_a, dict) or not isinstance(arm_b, dict):
        raise ValueError(f"Experiment {exp_name!r} missing arm_a.summary or arm_b.summary.")
    for key in _REQUIRED_SUMMARY_KEYS[exp_name]:
        for label, summ in (("arm_a", arm_a), ("arm_b", arm_b)):
            val = summ.get(key)
            if not _is_valid_number(val):
                raise ValueError(f"Experiment {exp_name!r} {label}.summary.{key} is missing or non-numeric ({val!r}).")
    return arm_a, arm_b


def load_required_experiments(
    log_dir: str | Path,
    *,
    min_pairs: int = 3,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and strictly validate all 4 required Phase 2 experiment files.

    Raises FileNotFoundError if any required file is absent, and ValueError on
    malformed JSON, insufficient pairs, missing timestamp_utc, or null/N/A metrics.
    """
    ld = Path(log_dir)
    experiments: dict[str, dict[str, Any]] = {}
    meta: dict[str, dict[str, Any]] = {}
    for exp_name in REQUIRED_EXPERIMENTS:
        fname = f"phase2_{exp_name}.json"
        path = ld / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing required experiment file for freeze: {path}")
        raw_bytes = path.read_bytes()
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Experiment file {path} must contain a JSON object.")
        pairs = data.get("pairs")
        if isinstance(pairs, bool) or not isinstance(pairs, int) or pairs < min_pairs:
            raise ValueError(f"Experiment {exp_name!r} requires at least {min_pairs} pairs (got {pairs!r}).")
        ts = data.get("timestamp_utc")
        if not isinstance(ts, str) or not ts.strip():
            raise ValueError(f"Experiment {exp_name!r} missing timestamp_utc.")
        _validate_arm_summary(exp_name, data)
        experiments[exp_name] = data
        meta[exp_name] = {
            "file": fname,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "pairs": pairs,
            "timestamp_utc": ts,
        }
    return experiments, meta


def decide_phase2_winners(
    *,
    t1_cram: dict[str, Any] | None = None,
    t2_preserve: dict[str, Any] | None = None,
    t3_budget: dict[str, Any] | None = None,
    t4_sampling: dict[str, Any] | None = None,
    require_all: bool = True,
) -> tuple[EngineProfile, list[dict[str, Any]]]:
    """Evaluate Phase 2 A/B summaries and return the frozen EngineProfile + decision log."""
    provided = {
        "t1_cram": t1_cram,
        "t2_preserve": t2_preserve,
        "t3_budget": t3_budget,
        "t4_sampling": t4_sampling,
    }
    if require_all:
        missing = [k for k in REQUIRED_EXPERIMENTS if provided[k] is None]
        if missing:
            raise ValueError(f"Missing required experiment(s): {', '.join(missing)}")

    base = EngineProfile(name="loq-6gb", description="LeanLLM v0.1.0 frozen LOQ 6 GB profile")
    fields = asdict(base)
    decisions: list[dict[str, Any]] = []

    if t1_cram is not None:
        a, b = _validate_arm_summary("t1_cram", t1_cram)
        p95_ok = float(b["median_ttft_p95_ms"]) <= float(a["median_ttft_p95_ms"]) * 1.05
        cache_ok = float(b["median_mean_cache_n"]) >= float(a["median_mean_cache_n"]) * 0.95
        keep_cram0 = p95_ok and cache_ok
        fields["cache_ram"] = 0 if keep_cram0 else 512
        decisions.append({
            "exp": "t1_cram",
            "chosen": fields["cache_ram"],
            "reason": "cram 0 kept (no P95/cache regression)" if keep_cram0 else "kept cram 512 (cram 0 regressed P95 or cache_n)",
            "arm_a_summary": dict(a),
            "arm_b_summary": dict(b),
        })

    if t2_preserve is not None:
        a, b = _validate_arm_summary("t2_preserve", t2_preserve)
        cache_rose = float(b["median_mean_cache_n"]) > float(a["median_mean_cache_n"])
        vram_ok = float(b["vram_peak_max_mb"]) <= 5600.0
        keep_preserve = cache_rose and vram_ok
        fields["reasoning_preserve"] = keep_preserve
        decisions.append({
            "exp": "t2_preserve",
            "chosen": keep_preserve,
            "reason": "preserve ON kept (cache_n rose & VRAM fits)" if keep_preserve else "kept --no-reasoning-preserve",
            "arm_a_summary": dict(a),
            "arm_b_summary": dict(b),
        })

    if t3_budget is not None:
        a, b = _validate_arm_summary("t3_budget", t3_budget)
        more_code = float(b["code_passed_total"]) > float(a["code_passed_total"])
        p95_ok = float(b["median_ttft_p95_ms"]) <= 20000.0
        keep_1024 = more_code and p95_ok
        fields["reasoning_budget"] = 1024 if keep_1024 else 256
        decisions.append({
            "exp": "t3_budget",
            "chosen": fields["reasoning_budget"],
            "reason": "budget 1024 kept (higher coding pass within 20s P95)" if keep_1024 else "kept budget 256",
            "arm_a_summary": dict(a),
            "arm_b_summary": dict(b),
        })

    if t4_sampling is not None:
        a, b = _validate_arm_summary("t4_sampling", t4_sampling)
        no_drop = (
            float(b["tool_parsed_total"]) >= float(a["tool_parsed_total"])
            and float(b["code_passed_total"]) >= float(a["code_passed_total"])
        )
        fields["top_k"] = 20 if no_drop else 0
        decisions.append({
            "exp": "t4_sampling",
            "chosen": f"top_k={fields['top_k']}",
            "reason": "kept model-card top_k=20 preset" if no_drop else "reverted to top_k=0 (tool/code drop)",
            "arm_a_summary": dict(a),
            "arm_b_summary": dict(b),
        })

    frozen_profile = EngineProfile(**fields)
    return frozen_profile, decisions


def build_frozen_manifest(
    profile: EngineProfile,
    decisions: list[dict[str, Any]],
    *,
    commit_sha: str | None = None,
    request_defaults: dict[str, Any] | None = None,
    backend_flags: dict[str, Any] | None = None,
    experiments: dict[str, dict[str, Any]] | None = None,
    engine_pin_path: str | Path | None = None,
) -> dict[str, Any]:
    prof_dict = profile.fingerprint()
    req_defaults = dict(request_defaults) if request_defaults is not None else default_request_defaults(profile)
    be_flags = default_backend_flags()
    if backend_flags is not None:
        be_flags.update(backend_flags)
    canonical = build_canonical_config_payload(
        backend_type="llamacpp",
        engine_args=profile.to_llama_server_args(model_path="model.gguf"),
        request_defaults=req_defaults,
        backend_flags=be_flags,
    )
    full_hash = compute_config_hash_full(canonical)

    pin_path = Path(engine_pin_path) if engine_pin_path is not None else (REPO_ROOT / "configs" / "engine_pin.json")
    if pin_path.is_file():
        engine_pin_sha: Any = hashlib.sha256(pin_path.read_bytes()).hexdigest()
    else:
        engine_pin_sha = na_value("configs/engine_pin.json not found")

    return {
        "schema_version": "frozen-v1",
        "version": "0.1.0",
        "frozen": True,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "commit": commit_sha or "unknown",
        "engine_pin_sha256": engine_pin_sha,
        "config_hash": full_hash[:16],
        "config_hash_full": full_hash,
        "profile": prof_dict,
        "request_defaults": req_defaults,
        "backend_flags": be_flags,
        "experiments": dict(experiments or {}),
        "decisions": decisions,
        "invalidated_gates_on_change": list(GATES_INVALIDATED_ON_CONFIG_CHANGE),
    }


def check_gate_freshness(
    frozen_manifest: dict[str, Any],
    gate_evidence_hashes: dict[str, str | None],
) -> dict[str, Any]:
    """Flag G3, G5, G6, G7 as stale whenever their recorded config_hash != frozen config_hash."""
    expected = frozen_manifest["config_hash"]
    stale: list[str] = []
    fresh: list[str] = []
    for gate in GATES_INVALIDATED_ON_CONFIG_CHANGE:
        actual = gate_evidence_hashes.get(gate)
        if actual == expected:
            fresh.append(gate)
        else:
            stale.append(gate)
    return {
        "expected_config_hash": expected,
        "fresh_gates": fresh,
        "stale_gates": stale,
        "all_fresh": len(stale) == 0,
    }


def save_frozen_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return p
