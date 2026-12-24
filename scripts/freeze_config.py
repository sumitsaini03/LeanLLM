#!/usr/bin/env python3
"""Freeze LeanLLM v0.1.0 configuration from Phase 2 A/B experiment JSONs.

Reads D:\\leanllm-logs\\phase2_{t1_cram,t2_preserve,t3_budget,t4_sampling}.json
(whichever exist), computes deterministic winners, and writes configs/frozen_v010.json
with a canonical SHA-256 config_hash.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from leanllm.freeze import build_frozen_manifest, decide_phase2_winners, save_frozen_manifest

LOG_DIR = Path(os.environ.get("LEANLLM_LOG_DIR", r"D:\leanllm-logs"))


def _load_opt(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="Freeze LeanLLM v0.1.0 config from Phase 2 results.")
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--out", default=str(REPO_ROOT / "configs" / "frozen_v010.json"))
    args = ap.parse_args()

    ld = Path(args.log_dir)
    profile, decisions = decide_phase2_winners(
        t1_cram=_load_opt(ld / "phase2_t1_cram.json"),
        t2_preserve=_load_opt(ld / "phase2_t2_preserve.json"),
        t3_budget=_load_opt(ld / "phase2_t3_budget.json"),
        t4_sampling=_load_opt(ld / "phase2_t4_sampling.json"),
    )
    manifest = build_frozen_manifest(profile, decisions, commit_sha=_git_short_sha())
    save_frozen_manifest(args.out, manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
