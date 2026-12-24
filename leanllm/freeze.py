"""Deterministic Phase 2 tuning decision & config freeze engine for LeanLLM v0.1.0.

Enforces:
  - Keep `-cram 0` over `512` if cache_n and all-turn TTFT P95 do not regress (>5% tolerance).
  - Keep `reasoning_preserve=True` if cache_n rises and VRAM stays under 5,600 MiB.
  - Keep `reasoning_budget=1024` over `256` if coding pass count improves without breaking 20 s P95.
  - Keep `top_k=20` model-card preset if tool parse & code pass do not drop.
  - Computes a canonical SHA-256 `config_hash` for frozen configs; any hash mismatch
    automatically marks G3, G5, G6, and G7 as STALE (must rerun).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from leanllm.config import EngineProfile

GATES_INVALIDATED_ON_CONFIG_CHANGE = ("G3", "G5", "G6", "G7")


def compute_config_hash(profile_dict: dict[str, Any]) -> str:
    canonical = json.dumps(profile_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def decide_phase2_winners(
    *,
    t1_cram: dict[str, Any] | None = None,
    t2_preserve: dict[str, Any] | None = None,
    t3_budget: dict[str, Any] | None = None,
    t4_sampling: dict[str, Any] | None = None,
) -> tuple[EngineProfile, list[dict[str, Any]]]:
    """Evaluate Phase 2 A/B summaries and return the frozen EngineProfile + decision log."""
    base = EngineProfile(name="loq-6gb", description="LeanLLM v0.1.0 frozen LOQ 6 GB profile")
    fields = asdict(base)
    decisions: list[dict[str, Any]] = []

    if t1_cram:
        a = t1_cram["arm_a"]["summary"]  # cram512
        b = t1_cram["arm_b"]["summary"]  # cram0
        p95_ok = b["median_ttft_p95_ms"] <= a["median_ttft_p95_ms"] * 1.05
        cache_ok = b["median_mean_cache_n"] >= a["median_mean_cache_n"] * 0.95
        keep_cram0 = p95_ok and cache_ok
        fields["cache_ram"] = 0 if keep_cram0 else 512
        decisions.append({
            "exp": "t1_cram",
            "chosen": fields["cache_ram"],
            "reason": "cram 0 kept (no P95/cache regression)" if keep_cram0 else "kept cram 512 (cram 0 regressed P95 or cache_n)",
        })

    if t2_preserve:
        a = t2_preserve["arm_a"]["summary"]  # no_preserve
        b = t2_preserve["arm_b"]["summary"]  # preserve_on
        cache_rose = b["median_mean_cache_n"] > a["median_mean_cache_n"]
        vram_ok = b["vram_peak_max_mb"] <= 5600.0
        keep_preserve = cache_rose and vram_ok
        fields["reasoning_preserve"] = keep_preserve
        decisions.append({
            "exp": "t2_preserve",
            "chosen": keep_preserve,
            "reason": "preserve ON kept (cache_n rose & VRAM fits)" if keep_preserve else "kept --no-reasoning-preserve",
        })

    if t3_budget:
        a = t3_budget["arm_a"]["summary"]  # budget256
        b = t3_budget["arm_b"]["summary"]  # budget1024
        more_code = b["code_passed_total"] > a["code_passed_total"]
        p95_ok = b["median_ttft_p95_ms"] <= 20000.0
        keep_1024 = more_code and p95_ok
        fields["reasoning_budget"] = 1024 if keep_1024 else 256
        decisions.append({
            "exp": "t3_budget",
            "chosen": fields["reasoning_budget"],
            "reason": "budget 1024 kept (higher coding pass within 20s P95)" if keep_1024 else "kept budget 256",
        })

    if t4_sampling:
        a = t4_sampling["arm_a"]["summary"]  # topk0_old
        b = t4_sampling["arm_b"]["summary"]  # topk20_card
        no_drop = (
            b["tool_parsed_total"] >= a["tool_parsed_total"]
            and b["code_passed_total"] >= a["code_passed_total"]
        )
        fields["top_k"] = 20 if no_drop else 0
        decisions.append({
            "exp": "t4_sampling",
            "chosen": f"top_k={fields['top_k']}",
            "reason": "kept model-card top_k=20 preset" if no_drop else "reverted to top_k=0 (tool/code drop)",
        })

    frozen_profile = EngineProfile(**fields)
    return frozen_profile, decisions


def build_frozen_manifest(
    profile: EngineProfile,
    decisions: list[dict[str, Any]],
    *,
    commit_sha: str | None = None,
) -> dict[str, Any]:
    prof_dict = profile.fingerprint()
    return {
        "version": "0.1.0",
        "frozen": True,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "commit": commit_sha or "unknown",
        "config_hash": compute_config_hash(prof_dict),
        "profile": prof_dict,
        "decisions": decisions,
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
