"""Tests for LeanLLM v0.1.0 CLI, packaging profile, and carried-over fixes 1-9."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from leanllm.cli import main as cli_main
from leanllm.config import get_profile
from scripts.bench_tasks import evaluate_turn_detail
from scripts.engine_guard import _run_monitor_loop
from scripts.run_soak_2h import (
    _build_server_args,
    check_commit_headroom_abort,
    evaluate_soak_summary,
)
from server.metrics_core import (
    compare_run_summaries,
    evaluate_all_turns_ttft_gate,
)
from server import telemetry_bridge as tb

_HTTP = "http"
_OLLAMA_URL = f"{_HTTP}://127.0.0.1:11434"
_OPENAI_URL = f"{_HTTP}://127.0.0.1:8000"


# ---------------------------------------------------------------------------
# Carried-over Fix 1: Bridge :8787 never adds engine key without caller token
# ---------------------------------------------------------------------------


def test_fix1_bridge_8787_rejects_unauthenticated_v1_and_checks_origin(monkeypatch, tmp_path: Path):
    key_file = tmp_path / "engine.key"
    key_file.write_text("engine-only-key", encoding="utf-8")
    monkeypatch.setenv("LEANLLM_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("LEANLLM_GATEWAY_TOKEN", "caller-gw-token")
    monkeypatch.delenv("LEANLLM_API_KEY", raising=False)

    tc = TestClient(tb.app)
    # No token -> 401
    r1 = tc.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r1.status_code == 401

    # Wrong token -> 401
    r2 = tc.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    assert r2.status_code == 401

    # Bad Host -> 403
    r3 = tc.get("/v1/models", headers={"Host": "evil.example:8787", "Authorization": "Bearer caller-gw-token"})
    assert r3.status_code == 403


# ---------------------------------------------------------------------------
# Carried-over Fix 2: Coding tasks graded by running their tests
# ---------------------------------------------------------------------------


def test_fix2_coding_tasks_graded_by_running_tests():
    case = {
        "id": "code_unit_test_demo",
        "kind": "code",
        "code_tests": "assert add_nums(2, 3) == 5\nassert add_nums(-1, 1) == 0",
    }
    good = evaluate_turn_detail(case, "```python\ndef add_nums(a, b):\n    return a + b\n```", [])
    assert good["code_passed"] is True
    assert good["task_passed"] is True

    bad = evaluate_turn_detail(case, "```python\ndef add_nums(a, b):\n    return a - b\n```", [])
    assert bad["code_passed"] is False
    assert bad["task_passed"] is False


# ---------------------------------------------------------------------------
# Carried-over Fix 3: TTFT gate covers ALL turns (fast cached + slow re-reads FAIL)
# ---------------------------------------------------------------------------


def test_fix3_ttft_gate_all_turns_fails_when_slow_rereads_push_p95_over_20s():
    # 18 fast cached turns (1.5 s) + 2 slow re-reads (35 s) -> n=20, P95 index is 19th (35 s) -> FAIL
    turns = [{"ttft_ms": 1500.0, "cache_hit": True} for _ in range(18)]
    turns += [{"ttft_ms": 35000.0, "cache_hit": False} for _ in range(2)]
    res = evaluate_all_turns_ttft_gate(turns, threshold_ms=20000.0)
    assert res["passed"] is False
    assert res["all_turns_n"] == 20
    assert res["all_turns_ttft_p95_ms"] == 35000.0
    assert res["slow_turns_over_threshold"] == 2

    # All turns under 20 s -> PASS
    ok_turns = [{"ttft_ms": 2500.0} for _ in range(19)] + [{"ttft_ms": 18000.0}]
    res_ok = evaluate_all_turns_ttft_gate(ok_turns, threshold_ms=20000.0)
    assert res_ok["passed"] is True


# ---------------------------------------------------------------------------
# Carried-over Fix 4: Expanded fingerprint + Compare mismatch flagging
# ---------------------------------------------------------------------------


def test_fix4_compare_flags_all_engine_and_sampling_fingerprint_mismatches():
    run_a = {
        "run_id": "a",
        "fingerprint": {
            "engine": "llama.cpp",
            "model": "qwen4-35b-a3b",
            "quant": "AD-IQ4_XS",
            "kv": "q8_0",
            "ctx": 32768,
            "flags": {
                "ub": 2048,
                "cram": 512,
                "ctxcp": 8,
                "cms": 8192,
                "reasoning": "on",
                "reasoning_budget": 256,
                "reasoning_preserve": False,
                "max_tokens": 1536,
                "temperature": 0.35,
                "top_k": 20,
                "top_p": 0.9,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
            },
        },
        "summary": {},
    }
    run_b = {
        "run_id": "b",
        "fingerprint": {
            "engine": "llama.cpp",
            "model": "qwen4-35b-a3b",
            "quant": "AD-IQ4_XS",
            "kv": "q8_0",
            "ctx": 32768,
            "flags": {
                "ub": 1024,
                "cram": 0,
                "ctxcp": 8,
                "cms": 2048,
                "reasoning": "on",
                "reasoning_budget": 1024,
                "reasoning_preserve": True,
                "max_tokens": 512,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.9,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
            },
        },
        "summary": {},
    }
    cmp = compare_run_summaries(run_a, run_b)
    assert cmp["config_mismatch_warning"] is True
    for expected_key in ("ub", "cram", "cms", "reasoning_budget", "reasoning_preserve", "max_tokens", "temperature"):
        assert expected_key in cmp["flag_mismatches"]
        assert expected_key in cmp["all_mismatches"]


# ---------------------------------------------------------------------------
# Carried-over Fixes 6 & 7: Soak null-field / short-duration fail + <2 GB abort
# ---------------------------------------------------------------------------


def test_fix6_soak_summary_fails_on_null_page_faults_or_short_duration():
    valid = {
        "actual_duration_s": 7200.0,
        "all_turns_ttft_p95_ms": 12000.0,
        "decode_drift_pct": 2.1,
        "page_faults_per_sec": 0.4,
        "vram_peak_mb": 4950.0,
        "commit_headroom_min_gb": 5.2,
        "crashed_or_hung": False,
        "abort_reason": None,
    }
    assert evaluate_soak_summary(valid, expected_duration_s=7200.0)["passed"] is True

    # Null page_faults_per_sec -> FAIL
    null_pf = {**valid, "page_faults_per_sec": None}
    r_pf = evaluate_soak_summary(null_pf, expected_duration_s=7200.0)
    assert r_pf["passed"] is False
    assert "page_faults_per_sec" in r_pf["null_fields"]

    # Short duration -> FAIL
    short = {**valid, "actual_duration_s": 1200.0}
    r_short = evaluate_soak_summary(short, expected_duration_s=7200.0)
    assert r_short["passed"] is False
    assert r_short["short_duration"] is True


def test_fix7_soak_aborts_cleanly_when_commit_headroom_under_2gb():
    assert check_commit_headroom_abort(4.5, min_headroom_gb=2.0) is None
    reason = check_commit_headroom_abort(1.4, min_headroom_gb=2.0)
    assert reason is not None
    assert "commit_headroom_below_2.0gb" in reason

    # Also verify --api-key-file, --fit off, and --reasoning-budget-message in server args
    args = _build_server_args(api_key_file=r"D:\leanllm-logs\soak_engine.key", reasoning_budget=256)
    assert "--api-key-file" in args
    assert "--api-key" not in args
    assert "--fit" in args and args[args.index("--fit") + 1] == "off"
    assert "--reasoning-budget-message" in args


# ---------------------------------------------------------------------------
# Carried-over Fix 8: engine_guard logs one line at start and on every action
# ---------------------------------------------------------------------------


def test_fix8_engine_guard_always_logs_guard_start_line(tmp_path: Path):
    log_path = tmp_path / "guard.jsonl"
    rc = _run_monitor_loop(
        mode="watch",
        log_jsonl=str(log_path),
        health_url=None,
        pid=None,
        interval_s=0.01,
        duration_s=0.05,
        max_samples=1,
        health_timeout_s=0.5,
        max_consecutive_failures=3,
        max_health_latency_ms=5000.0,
        startup_grace_s=0.0,
        stall_timeout_s=None,
        allow_restart=False,
        restart_cmd=None,
        max_restarts=1,
        pin_path=None,
    )
    assert rc == 0
    lines = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) >= 2
    assert lines[0]["event"] == "guard_start"


# ---------------------------------------------------------------------------
# CLI & Profile Tests (leanllm run, attach, doctor)
# ---------------------------------------------------------------------------


def test_cli_run_attach_doctor_and_loq_6gb_profile(capsys, tmp_path: Path):
    prof = get_profile("loq-6gb")
    cmd = prof.to_llama_server_args(model_path="model.gguf", api_key_file=str(tmp_path / "k.key"))
    assert "--fit" in cmd and "off" in cmd
    assert "--reasoning-budget-message" in cmd
    assert "--api-key-file" in cmd
    assert "-ub" in cmd and "2048" in cmd
    assert "-t" in cmd and "4" in cmd
    assert "-ctxcp" in cmd and "8" in cmd

    missing_local = str(tmp_path / "missing_local.json")

    # leanllm run --dry-run (isolated from any local.json and frozen config)
    rc_run = cli_main([
        "run",
        "--model", "model.gguf",
        "--profile", "loq-6gb",
        "--ignore-frozen",
        "--local-config", missing_local,
        "--dry-run",
    ])
    assert rc_run == 0
    out_run = json.loads(capsys.readouterr().out)
    assert out_run["mode"] == "managed"
    assert out_run["profile"] == "loq-6gb"

    # leanllm run --dry-run against committed frozen config with explicit --lora (no local.json)
    rc_frozen = cli_main([
        "run",
        "--model", "model.gguf",
        "--lora", "lora.gguf",
        "--local-config", missing_local,
        "--dry-run",
    ])
    assert rc_frozen == 0
    out_frozen = json.loads(capsys.readouterr().out)
    assert out_frozen["config_source"] == "frozen"
    assert out_frozen["config_hash"] == "41b7651d5e712be3"

    # leanllm attach --dry-run
    rc_att = cli_main(["attach", "--backend", "ollama", "--url", _OLLAMA_URL, "--dry-run"])
    assert rc_att == 0
    out_att = json.loads(capsys.readouterr().out)
    assert out_att["adapter"]["backend_type"] == "ollama"
    assert out_att["adapter"]["capabilities"]["ollama_native_passthrough"] is True

    # leanllm attach refuses non-loopback without gateway token
    with pytest.raises(ValueError, match="Refusing non-loopback bind"):
        cli_main(["attach", "--backend", "openai", "--url", _OPENAI_URL, "--host", "0.0.0.0", "--dry-run"])

    # leanllm doctor --json
    rc_doc = cli_main(["doctor", "--backend", "llamacpp", "--engine-port", "59999", "--json"])
    assert rc_doc == 0
    out_doc = json.loads(capsys.readouterr().out)
    assert "ram" in out_doc and "ports" in out_doc
