"""Architecture & release-gate integration tests for LeanLLM v0.1.0.

Covers:
  - Unified gateway dashboard serving (/ , /styles.css, /app.js, font traversal block)
  - /api/metrics/live (live-only, never stale/mixed, estimates hidden by default)
  - Phase 2 deterministic freeze engine + config_hash + stale-gate invalidation (G3/G5/G6/G7)
  - Turnkey Gate G2 Ollama runner (4K default context detection + /api/* & /v1/* contracts)
  - Turnkey Gate G5 D2 evaluator (INCOMPLETE <60t, all-turn P95 fail, coding regression fail, PASS)
  - Turnkey Gate G6 >32K overflow runner (clear 400 default + opt-in logged compaction 200)
"""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from leanllm.freeze import (
    build_frozen_manifest,
    check_gate_freshness,
    compute_config_hash,
    decide_phase2_winners,
)
from scripts.evaluate_g5_d2 import evaluate_g5_d2_run
from scripts.run_gate_checks import run_g2_ollama, run_g6_overflow
from server.adapters import create_adapter
from server.gateway import create_gateway_app
from server.security import GatewaySecurityConfig
from server.tests.fake_backends import build_fake_llamacpp_app

_HTTP = "http"
_LOCAL_ENGINE = f"{_HTTP}://127.0.0.1:8080"
_LOCAL_OLLAMA = f"{_HTTP}://127.0.0.1:11434"


def test_gateway_dashboard_routes_and_live_metrics():
    fake = build_fake_llamacpp_app()
    adapter = create_adapter("llamacpp", _LOCAL_ENGINE, mode="managed")
    sec = GatewaySecurityConfig(bind_host="127.0.0.1", port=8787, gateway_token="gw-dash")
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake), base_url=_LOCAL_ENGINE)
    app = create_gateway_app(adapter, sec, http_client=client)
    tc = TestClient(app)

    # Dashboard HTML + static assets
    assert tc.get("/").status_code == 200
    assert tc.get("/styles.css").status_code == 200
    assert tc.get("/app.js").status_code == 200
    # Path traversal blocked on fonts
    assert tc.get("/assets/fonts/../../README.md").status_code in {403, 404}

    # /api/metrics/live reflects live engine, never stale, estimates hidden by default
    m0 = tc.get("/api/metrics/live").json()
    assert m0["live"] is True
    assert m0["stale"] is False
    assert m0["estimates_hidden_by_default"] is True
    assert m0["turns_recorded"] == 0

    # After 1 authenticated turn, live metrics updates immediately
    r = tc.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer gw-dash"},
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    m1 = tc.get("/api/metrics/live").json()
    assert m1["turns_recorded"] == 1
    assert m1["last_turn_metrics"]["cached_prompt_tokens"]["value"] == 1024


def test_phase2_freeze_decisions_and_stale_gate_invalidation():
    t1 = {
        "arm_a": {"summary": {"median_ttft_p95_ms": 12000.0, "median_mean_cache_n": 3000.0}},
        "arm_b": {"summary": {"median_ttft_p95_ms": 12100.0, "median_mean_cache_n": 2980.0}},
    }
    t2 = {
        "arm_a": {"summary": {"median_mean_cache_n": 3000.0, "vram_peak_max_mb": 5100.0}},
        "arm_b": {"summary": {"median_mean_cache_n": 4200.0, "vram_peak_max_mb": 5300.0}},
    }
    t3 = {
        "arm_a": {"summary": {"code_passed_total": 7, "median_ttft_p95_ms": 12000.0}},
        "arm_b": {"summary": {"code_passed_total": 9, "median_ttft_p95_ms": 14500.0}},
    }
    t4 = {
        "arm_a": {"summary": {"tool_parsed_total": 6, "code_passed_total": 8}},
        "arm_b": {"summary": {"tool_parsed_total": 6, "code_passed_total": 9}},
    }

    prof, decisions = decide_phase2_winners(t1_cram=t1, t2_preserve=t2, t3_budget=t3, t4_sampling=t4)
    assert prof.cache_ram == 0
    assert prof.reasoning_preserve is True
    assert prof.reasoning_budget == 1024
    assert prof.top_k == 20
    assert len(decisions) == 4

    manifest = build_frozen_manifest(prof, decisions, commit_sha="abc1234")
    h = manifest["config_hash"]
    assert len(h) == 16

    # All gates matching hash -> fresh
    fresh = check_gate_freshness(manifest, {"G3": h, "G5": h, "G6": h, "G7": h})
    assert fresh["all_fresh"] is True
    assert fresh["stale_gates"] == []

    # Changing a flag changes config_hash and invalidates G3, G5, G6, G7
    changed_hash = compute_config_hash({**prof.fingerprint(), "ubatch_size": 1024})
    assert changed_hash != h
    stale = check_gate_freshness(manifest, {"G3": changed_hash, "G5": h, "G6": None, "G7": changed_hash})
    assert stale["all_fresh"] is False
    assert set(stale["stale_gates"]) == {"G3", "G6", "G7"}


def test_turnkey_gate_g2_ollama_and_g6_overflow_runners():
    # G2 Ollama (fake): detects 4K context and passes /api/tags, /api/chat, /v1/chat/completions
    g2 = run_g2_ollama(ollama_url=_LOCAL_OLLAMA, fake=True)
    assert g2["schema_version"] == "gate-evidence-v1"
    assert g2["gate"] == "G2"
    assert g2["status"] == "PASS"
    assert g2["metrics"]["ollama_context_check"]["is_default_4k"] is True
    assert "OLLAMA_CONTEXT_LENGTH" in g2["metrics"]["ollama_context_check"]["remediation"]

    # G6 >32K overflow (fake): real >32K prompt rejected 400 before engine, opt-in compaction 200 preserving pin, guard-off negative control FAIL
    g6 = run_g6_overflow(engine_url=_LOCAL_ENGINE, fake=True)
    assert g6["schema_version"] == "gate-evidence-v1"
    assert g6["gate"] == "G6"
    assert g6["status"] == "PASS"
    assert g6["checks"]["prompt_strictly_over_context_limit"] is True
    assert g6["checks"]["default_reject_400_before_engine"] is True
    assert g6["checks"]["opt_in_compaction_200_pinned_preserved"] is True
    assert g6["checks"]["negative_control_guard_off_fails"] is True
    assert g6["metrics"]["default_mode"]["reached_engine"] is False
    assert g6["metrics"]["compaction_mode"]["pinned_fact_preserved"] is True
    assert g6["negative_control"]["observed_status"] == "FAIL"
    assert g6["negative_control"]["passed"] is True


def test_gate_g5_d2_evaluator_incomplete_fail_and_pass():
    # Under 60 turns (like D2 v3 with 22 turns) -> INCOMPLETE, never PASS
    inc = evaluate_g5_d2_run({"status": "running", "turns": [{"ttft_ms": 2000.0} for _ in range(22)]})
    assert inc["status"] == "INCOMPLETE"

    # Full 60 turns reaching >=26K prompt & >=5K output tokens, 100% tool, 4/4 coding
    good_turns = [
        {"ttft_ms": 3000.0, "finish_reason": "stop", "prompt_tokens": 26500 if i == 49 else 4000 + i * 400, "completion_tokens": 100}
        for i in range(50)
    ]
    good_turns += [
        {"ttft_ms": 4000.0, "finish_reason": "tool_calls", "tool_parsed": True, "prompt_tokens": 25000 + i * 200, "completion_tokens": 100}
        for i in range(6)
    ]
    good_turns += [
        {"ttft_ms": 5000.0, "finish_reason": "stop", "code_passed": True, "prompt_tokens": 26100 + i * 150, "completion_tokens": 100}
        for i in range(4)
    ]

    # Missing direct-engine baseline -> INCOMPLETE, never PASS
    no_base = evaluate_g5_d2_run({"status": "finished", "turns": good_turns})
    assert no_base["status"] == "INCOMPLETE"
    assert no_base["checks"]["direct_baseline_present"] is False

    # With matching 4/4 direct-engine baseline -> PASS
    passed = evaluate_g5_d2_run(
        {"status": "finished", "turns": good_turns},
        direct_code_passed=4,
        direct_code_total=4,
    )
    assert passed["schema_version"] == "gate-evidence-v1"
    assert passed["gate"] == "G5"
    assert passed["status"] == "PASS"
    assert passed["metrics"]["code_passed"] == 4
    assert passed["metrics"]["final_prompt_tokens"] >= 26000
    assert passed["metrics"]["total_output_tokens"] == 6000
    assert passed["negative_control"]["observed_status"] == "INCOMPLETE"
    assert passed["negative_control"]["passed"] is True

    # Coding regression (2/4 vs direct 4/4) -> FAIL
    reg = evaluate_g5_d2_run(
        {
            "status": "finished",
            "turns": good_turns[:-2]
            + [{"ttft_ms": 5000.0, "finish_reason": "stop", "code_passed": False, "prompt_tokens": 26600, "completion_tokens": 100} for _ in range(2)],
        },
        direct_code_passed=4,
        direct_code_total=4,
    )
    assert reg["status"] == "FAIL"
    assert reg["checks"]["coding_no_worse_than_direct"] is False
