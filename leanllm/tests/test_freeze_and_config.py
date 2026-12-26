"""Fail-first tests for D8 and D12: frozen profile loading, canonical config_hash, fingerprint readback, and status codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from leanllm import cli as cli_mod
from leanllm.config import EngineProfile


def _make_exp(pairs: int = 3, **summary_overrides) -> dict:
    base_a = {
        "median_ttft_p95_ms": 12000.0,
        "median_mean_cache_n": 3000.0,
        "vram_peak_max_mb": 5100.0,
        "code_passed_total": 7,
        "tool_parsed_total": 6,
    }
    base_b = {
        "median_ttft_p95_ms": 12100.0,
        "median_mean_cache_n": 3200.0,
        "vram_peak_max_mb": 5200.0,
        "code_passed_total": 8,
        "tool_parsed_total": 6,
    }
    base_b.update(summary_overrides)
    return {
        "pairs": pairs,
        "timestamp_utc": "2026-12-25T00:00:00Z",
        "arm_a": {"summary": base_a},
        "arm_b": {"summary": base_b},
    }


def _write_all_exps(log_dir: Path, *, omit: str | None = None, pairs: int = 3) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    for key in ("t1_cram", "t2_preserve", "t3_budget", "t4_sampling"):
        if key == omit:
            continue
        (log_dir / f"phase2_{key}.json").write_text(json.dumps(_make_exp(pairs=pairs)), encoding="utf-8")


def test_freeze_fails_hard_when_any_experiment_missing(tmp_path: Path):
    from leanllm.freeze import decide_phase2_winners, load_required_experiments

    # Direct decide_phase2_winners must fail when any arm missing
    with pytest.raises(ValueError, match="Missing required experiment"):
        decide_phase2_winners(t1_cram=_make_exp(), t2_preserve=None, t3_budget=_make_exp(), t4_sampling=_make_exp())

    # File loader must fail when any of the 4 files is missing
    for missing in ("t1_cram", "t2_preserve", "t3_budget", "t4_sampling"):
        d = tmp_path / f"miss_{missing}"
        _write_all_exps(d, omit=missing)
        with pytest.raises(FileNotFoundError, match=missing):
            load_required_experiments(d)

    # Under 3 pairs must fail
    d_short = tmp_path / "short_pairs"
    _write_all_exps(d_short, pairs=2)
    with pytest.raises(ValueError, match="pairs"):
        load_required_experiments(d_short)

    # All 4 present -> records sha256 + pairs
    d_ok = tmp_path / "all_ok"
    _write_all_exps(d_ok, pairs=3)
    exps, meta = load_required_experiments(d_ok)
    assert set(exps.keys()) == {"t1_cram", "t2_preserve", "t3_budget", "t4_sampling"}
    for key in exps:
        assert len(meta[key]["sha256"]) == 64
        assert meta[key]["pairs"] == 3


def test_config_hash_ignores_prose_and_paths_but_changes_on_real_args():
    from leanllm.freeze import compute_config_hash

    p1 = EngineProfile(name="loq-6gb", description="one description", cache_ram=512, top_k=20)
    p2 = EngineProfile(name="renamed", description="different prose", cache_ram=512, top_k=20)
    cmd1 = p1.to_llama_server_args(model_path="/a/m.gguf", engine_exe="llama-server", host="127.0.0.1", port=8080, api_key_file="/k1")
    cmd2 = p2.to_llama_server_args(model_path="/b/other.gguf", engine_exe="/usr/bin/llama-server", host="127.0.0.1", port=9090, api_key_file="/k2")

    assert compute_config_hash(p1.fingerprint()) == compute_config_hash(p2.fingerprint())
    assert compute_config_hash({"backend_type": "llamacpp", "engine_args": cmd1}) == compute_config_hash(
        {"backend_type": "llamacpp", "engine_args": cmd2}
    )

    p3 = EngineProfile(name="loq-6gb", description="one description", cache_ram=0, top_k=20)
    assert compute_config_hash(p1.fingerprint()) != compute_config_hash(p3.fingerprint())

    # Backend flag change must change hash
    h_base = compute_config_hash(
        {"backend_type": "llamacpp", "engine_args": cmd1, "backend_flags": {"allow_compaction": False}}
    )
    h_cmp = compute_config_hash(
        {"backend_type": "llamacpp", "engine_args": cmd1, "backend_flags": {"allow_compaction": True}}
    )
    assert h_base != h_cmp


def test_run_loads_frozen_config_ignores_local_tuning_and_stamps_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from leanllm.freeze import build_frozen_manifest, save_frozen_manifest

    state_dir = tmp_path / "home"
    monkeypatch.setenv("LEANLLM_HOME", str(state_dir))

    frozen_prof = EngineProfile(
        name="loq-6gb",
        description="frozen",
        cache_ram=0,
        ctx_checkpoints=4,
        top_k=0,
        reasoning_budget=1024,
        reasoning_preserve=True,
    )
    manifest = build_frozen_manifest(frozen_prof, [], commit_sha="deadbee")
    frozen_path = tmp_path / "frozen_v010.json"
    save_frozen_manifest(frozen_path, manifest)

    # Sneaky tuning keys in local.json MUST be ignored
    local_cfg_path = tmp_path / "local.json"
    local_cfg_path.write_text(
        json.dumps({"model_path": "m.gguf", "cache_ram": 9999, "top_k": 77, "ctx_size": 1024}),
        encoding="utf-8",
    )

    rc = cli_mod.main(
        [
            "run",
            "--frozen-config",
            str(frozen_path),
            "--local-config",
            str(local_cfg_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    cmd = out["engine_cmd"]
    assert cmd[cmd.index("-cram") + 1] == "0"
    assert cmd[cmd.index("-ctxcp") + 1] == "4"
    assert cmd[cmd.index("--top-k") + 1] == "0"
    assert cmd[cmd.index("--reasoning-budget") + 1] == "1024"
    assert "--reasoning-preserve" in cmd
    assert out["config_source"] == "frozen"
    assert out["config_hash"] == manifest["config_hash"]
    assert "cache_ram" in captured.err

    # CLI override must recompute config_hash and mark frozen+override
    rc_ov = cli_mod.main(
        [
            "run",
            "--frozen-config",
            str(frozen_path),
            "--local-config",
            str(local_cfg_path),
            "--cache-ram",
            "512",
            "--dry-run",
        ]
    )
    assert rc_ov == 0
    out_ov = json.loads(capsys.readouterr().out)
    assert out_ov["config_source"] == "frozen+override"
    assert "cache_ram" in out_ov["overridden_fields"]
    assert out_ov["engine_cmd"][out_ov["engine_cmd"].index("-cram") + 1] == "512"
    assert out_ov["config_hash"] != manifest["config_hash"]


def test_parse_engine_fingerprint_reads_real_argv_never_hardcoded_zero():
    from leanllm.config import parse_engine_fingerprint

    cmd = [
        "llama-server",
        "-m",
        "model.gguf",
        "-c",
        "32768",
        "-ub",
        "2048",
        "-t",
        "4",
        "-cram",
        "512",
        "-ctxcp",
        "8",
        "--top-k",
        "20",
        "--no-reasoning-preserve",
        "--reasoning-budget",
        "256",
    ]
    fp = parse_engine_fingerprint(cmd, props={"default_generation_settings": {"n_ctx": 16384}, "total_slots": 1})
    assert fp["cram"] == 512
    assert fp["ctxcp"] == 8
    assert fp["top_k"] == 20
    assert fp["ctx"] == 32768
    assert fp["reasoning_preserve"] is False
    # Absent flag must be N/A with reason, NEVER 0
    assert fp["cms"] == {"value": "N/A", "reason": "flag not present in argv or /props"}
    # /props mismatch must be flagged
    assert fp["props_mismatch"] is True
    assert "ctx" in fp["props_mismatches"]


def test_status_exit_codes_and_na_value_helper():
    from leanllm.config import na_value, status_exit_code

    assert status_exit_code("PASS") == 0
    assert status_exit_code("FAIL") != 0
    assert status_exit_code("INCOMPLETE") != 0
    assert status_exit_code("UNTESTED") != 0
    assert status_exit_code("BLOCKED") != 0
    with pytest.raises(ValueError):
        status_exit_code("UNKNOWN")
    assert na_value("sensor missing") == {"value": "N/A", "reason": "sensor missing"}
    with pytest.raises(ValueError):
        na_value("")


def test_frozen_manifest_preserves_lora_enabled_and_run_rejects_local_lora_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from leanllm.config import load_frozen_profile
    from leanllm.freeze import build_frozen_manifest, save_frozen_manifest

    monkeypatch.setenv("LEANLLM_HOME", str(tmp_path / "home"))
    prof = EngineProfile(name="loq-6gb", description="lora test", cache_ram=0, reasoning_preserve=True)

    # Partial backend_flags must preserve lora_enabled=True AND fill remaining defaults
    m_lora = build_frozen_manifest(prof, [], commit_sha="abc1234", backend_flags={"lora_enabled": True})
    m_no_lora = build_frozen_manifest(prof, [], commit_sha="abc1234", backend_flags={"lora_enabled": False})
    assert m_lora["backend_flags"]["lora_enabled"] is True
    assert m_lora["backend_flags"]["request_timeout_s"] == 600.0
    assert m_lora["config_hash"] != m_no_lora["config_hash"]

    p_lora = tmp_path / "frozen_lora.json"
    p_no_lora = tmp_path / "frozen_nolora.json"
    save_frozen_manifest(p_lora, m_lora)
    save_frozen_manifest(p_no_lora, m_no_lora)

    _, verified = load_frozen_profile(p_lora)
    assert verified["backend_flags"]["lora_enabled"] is True
    assert verified["config_hash"] == m_lora["config_hash"]

    local_with_lora = tmp_path / "local_lora.json"
    local_with_lora.write_text(json.dumps({"model_path": "m.gguf", "lora_path": "a.gguf"}), encoding="utf-8")
    local_no_lora = tmp_path / "local_nolora.json"
    local_no_lora.write_text(json.dumps({"model_path": "m.gguf"}), encoding="utf-8")

    # Matching local lora_path + frozen lora_enabled=True -> PASS with identical hash
    rc_ok = cli_mod.main(["run", "--frozen-config", str(p_lora), "--local-config", str(local_with_lora), "--dry-run"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["config_source"] == "frozen"
    assert out_ok["config_hash"] == m_lora["config_hash"]

    # Implicit local.json lora_path mismatch against frozen lora_enabled=False -> FAIL hard
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["run", "--frozen-config", str(p_no_lora), "--local-config", str(local_with_lora), "--dry-run"])
    assert exc.value.code != 0

    # Explicit CLI --lora override -> allowed, marked frozen+override, recomputed hash
    rc_ov = cli_mod.main(
        ["run", "--frozen-config", str(p_no_lora), "--local-config", str(local_no_lora), "--lora", "a.gguf", "--dry-run"]
    )
    assert rc_ov == 0
    cap_ov = capsys.readouterr()
    out_ov = json.loads(cap_ov.out)
    assert out_ov["config_source"] == "frozen+override"
    assert "lora_enabled" in out_ov["overridden_fields"]
    assert out_ov["config_hash"] == m_lora["config_hash"]
    assert "lora_enabled" in cap_ov.err

