#!/usr/bin/env python3
"""Freeze LeanLLM v0.1.0 configuration from Phase 2 A/B experiment JSONs.

Fails hard (exit 1, writes NO output file) if ANY of the 4 required files:
  - phase2_t1_cram.json
  - phase2_t2_preserve.json
  - phase2_t3_budget.json
  - phase2_t4_sampling.json
is missing, invalid JSON, has < 3 pairs, contains null / "N/A" summary values,
disagrees on lora_enabled, or omits lora_enabled without an explicit flag.
Records each experiment file's code-computed SHA-256 and pairs count.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from leanllm.freeze import save_frozen_manifest
from scripts.evidence_schema import (
    build_frozen_manifest_compat,
    decide_phase2_winners_compat,
    derive_experiments_backend_flags,
    git_short_sha,
    load_required_experiments_compat,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze LeanLLM v0.1.0 config from Phase 2 results.")
    ap.add_argument("--log-dir", default=os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "configs" / "frozen_v010.json"))
    ap.add_argument("--min-pairs", type=int, default=3)
    lora_grp = ap.add_mutually_exclusive_group()
    lora_grp.add_argument(
        "--lora-enabled",
        dest="lora_enabled",
        action="store_true",
        default=None,
        help="Explicitly confirm lora_enabled=true (required only for legacy experiment JSONs lacking lora_enabled; conflicts fail hard).",
    )
    lora_grp.add_argument(
        "--no-lora-enabled",
        dest="lora_enabled",
        action="store_false",
        help="Explicitly confirm lora_enabled=false (required only for legacy experiment JSONs lacking lora_enabled; conflicts fail hard).",
    )
    args = ap.parse_args(argv)

    try:
        exps, exp_meta = load_required_experiments_compat(args.log_dir, min_pairs=args.min_pairs)
        backend_flags = derive_experiments_backend_flags(exps, explicit_lora_enabled=args.lora_enabled)
        profile, decisions = decide_phase2_winners_compat(exps)
        manifest = build_frozen_manifest_compat(
            profile,
            decisions,
            commit_sha=git_short_sha(REPO_ROOT),
            experiments=exp_meta,
            backend_flags=backend_flags,
        )
    except Exception as exc:
        print(f"ERROR: freeze_config failed: {exc}", file=sys.stderr)
        return 1

    save_frozen_manifest(args.out, manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
