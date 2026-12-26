"""FAIL-FIRST regression tests for Wave 2 defects D7, D10, D11, D12, D13, D14.

Tests verify strict contract requirements from docs/swarm/CONTRACTS_GATEWAY.md and
docs/swarm/CONTRACTS_RUNTIME.md with zero GPU, zero network, and zero real engine calls.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _make_turn(
    idx: int,
    *,
    ttft_ms: float = 1200.0,
    prompt_tokens: int = 27000,
    completion_tokens: int = 100,
    finish_reason: str = "stop",
    truncated: bool = False,
    tool_parsed: bool | None = None,
    code_passed: bool | None = None,
    turn_status: str = "ok",
    status_code: int = 200,
) -> dict[str, Any]:
    return {
        "turn_idx": idx,
        "ttft_ms": ttft_ms,
        "reported_prompt_tokens": prompt_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "truncated": truncated,
        "tool_parsed": tool_parsed,
        "code_passed": code_passed,
        "turn_status": turn_status,
        "status_code": status_code,
    }


def _valid_60_turn_run(
    *,
    n_turns: int = 60,
    tool_turns: int = 6,
    code_turns: int = 4,
    code_passed_n: int = 4,
    final_prompt_tokens: int = 27500,
    completion_per_turn: int = 100,
    config_hash: str = "0123456789abcdef",
) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for i in range(1, n_turns + 1):
        tp: bool | None = True if i <= tool_turns else None
        cp: bool | None = None
        if tool_turns < i <= tool_turns + code_turns:
            cp = (i - tool_turns) <= code_passed_n
        pt = final_prompt_tokens if i == n_turns else min(final_prompt_tokens, 2000 + i * 400)
        turns.append(
            _make_turn(
                i,
                prompt_tokens=pt,
                completion_tokens=completion_per_turn,
                tool_parsed=tp,
                code_passed=cp,
            )
        )
    return {
        "schema_version": "run-record-v1",
        "run_id": "20261225T000000Z-g5-test",
        "run_type": "g5_session",
        "status": "finished",
        "config_hash": config_hash,
        "config_hash_full": config_hash * 4,
        "turns": turns,
    }


def _valid_experiment_json(exp: str, arm_a_name: str, arm_b_name: str, pairs: int = 3) -> dict[str, Any]:
    summary_a = {
        "n_runs": pairs,
        "median_ttft_p95_ms": 12000.0,
        "median_mean_cache_n": 14000.0,
        "median_decode_tps": 17.5,
        "code_passed_total": 6,
        "code_total": 9,
        "tool_parsed_total": 6,
        "tool_total": 6,
        "truncated_total": 0,
        "vram_peak_max_mb": 5100.0,
        "ram_avail_min_gb": 3.5,
    }
    summary_b = {
        "n_runs": pairs,
        "median_ttft_p95_ms": 11800.0,
        "median_mean_cache_n": 14200.0,
        "median_decode_tps": 17.8,
        "code_passed_total": 7,
        "code_total": 9,
        "tool_parsed_total": 6,
        "tool_total": 6,
        "truncated_total": 0,
        "vram_peak_max_mb": 5150.0,
        "ram_avail_min_gb": 3.4,
    }
    return {
        "schema_version": "run-record-v1",
        "run_type": "tuning_pair",
        "experiment": exp,
        "timestamp_utc": "2026-12-25T01:00:00Z",
        "pairs": pairs,
        "pair_order": ["A1", "B1", "A2", "B2", "A3", "B3"][: pairs * 2],
        "backend_flags": {"lora_enabled": False},
        "fingerprint": {"lora_enabled": False},
        "arm_a": {"name": arm_a_name, "summary": summary_a, "runs": []},
        "arm_b": {"name": arm_b_name, "summary": summary_b, "runs": []},
    }


# ---------------------------------------------------------------------------
# D7: No script starts server.telemetry_bridge; soak uses gateway + token + sensors
# ---------------------------------------------------------------------------


def test_d7_no_script_starts_telemetry_bridge() -> None:
    offenders: list[str] = []
    patterns = (
        r"-m\s+server\.telemetry_bridge",
        r"uvicorn\s+server\.telemetry_bridge",
        r"server\.telemetry_bridge:app",
    )
    for path in sorted(SCRIPTS_DIR.iterdir()):
        if not path.is_file() or path.suffix not in {".py", ".ps1", ".sh", ".bat", ".cmd"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            if re.search(pat, text):
                offenders.append(f"{path.name}: matches {pat}")
    assert offenders == [], f"Scripts must NOT start telemetry_bridge: {offenders}"


def test_d7_soak_uses_leanllm_gateway_token_and_sensor_regression_check() -> None:
    soak_src = (SCRIPTS_DIR / "run_soak_2h.py").read_text(encoding="utf-8")
    assert "LEANLLM_API_KEY" not in soak_src
    assert "server.telemetry_bridge" not in soak_src
    assert "leanllm" in soak_src
    assert "LEANLLM_GATEWAY_TOKEN" in soak_src

    from scripts import run_soak_2h as soak

    # Pilot sensor that disappears in soak MUST fail
    summary = {
        "actual_duration_s": 7200.0,
        "all_turns_ttft_p95_ms": 12000.0,
        "decode_drift_pct": 2.0,
        "page_faults_per_sec": 0.5,
        "vram_peak_mb": 4900.0,
        "commit_headroom_min_gb": 5.0,
        "crashed_or_hung": False,
        "abort_reason": None,
        "present_sensors": ["vram_used_mb", "commit_headroom_gb"],
    }
    res = soak.evaluate_soak_summary(
        summary,
        expected_duration_s=7200.0,
        pilot_present_sensors=["vram_used_mb", "commit_headroom_gb", "gpu_power_w"],
    )
    assert res["passed"] is False
    assert "gpu_power_w" in res["missing_sensors"]
    assert res["status"] == "FAIL"


# ---------------------------------------------------------------------------
# D10: Honest G6 overflow (real >32K prompt, negative control, exit != 0 on UNTESTED)
# ---------------------------------------------------------------------------


def _make_contract_gateway(
    allow_compaction: bool,
    guard_enabled: bool,
    seen: list[dict[str, Any]],
) -> Any:
    import math

    app = FastAPI()
    app.state.compaction_log = []

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "config_hash": "abcdef0123456789", "config_hash_full": "abcdef0123456789" * 4}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        assert "x_prompt_tokens" not in body
        msgs = list(body.get("messages") or [])
        est = math.ceil(len(json.dumps(msgs).encode("utf-8")) / 4)
        reserved = int(body.get("max_tokens") or 0)
        if guard_enabled and est + reserved > 32768:
            if not allow_compaction:
                return JSONResponse(
                    {"error": {"code": "context_limit_exceeded", "message": "overflow"}},
                    status_code=400,
                )
            preserved = [
                m for m in msgs
                if m.get("role") == "system" or m.get("pinned") or "PIN_G6=" in str(m.get("content") or "")
            ]
            compacted = preserved + [msgs[-1]]
            comp_est = math.ceil(len(json.dumps(compacted).encode("utf-8")) / 4)
            app.state.compaction_log.append({
                "original_prompt_tokens": est,
                "compacted_prompt_tokens": comp_est,
                "dropped_messages": len(msgs) - len(compacted),
            })
            body["messages"] = compacted
        seen.append(body)
        return {"choices": [{"message": {"role": "assistant", "content": "PIN_G6=OMEGA-900"}, "finish_reason": "stop"}]}

    return app


def test_d10_g6_sends_real_over_32k_prompt_and_has_negative_control() -> None:
    from scripts import run_gate_checks as rgc

    seen_reject: list[dict[str, Any]] = []
    seen_compact: list[dict[str, Any]] = []
    seen_neg: list[dict[str, Any]] = []

    rej_app = _make_contract_gateway(allow_compaction=False, guard_enabled=True, seen=seen_reject)
    cmp_app = _make_contract_gateway(allow_compaction=True, guard_enabled=True, seen=seen_compact)
    neg_app = _make_contract_gateway(allow_compaction=False, guard_enabled=False, seen=seen_neg)

    res = rgc.run_g6_overflow(
        engine_url="http://127.0.0.1:8080",
        context_limit=32768,
        fake=True,
        reject_app=rej_app,
        compact_app=cmp_app,
        neg_guard_off_app=neg_app,
        engine_seen_requests_reject=seen_reject,
        engine_seen_requests_compact=seen_compact,
    )
    assert res["schema_version"] == "gate-evidence-v1"
    assert res["gate"] == "G6"
    assert res["status"] == "PASS"
    assert res["config_hash"] == "abcdef0123456789"
    assert "x_prompt_tokens" not in json.dumps(res)
    # Must prove actual prompt exceeded 32K tokens and default guard blocked before reaching engine
    default_mode = res["metrics"]["default_mode"]
    assert default_mode["actual_prompt_tokens"] > 32768
    assert default_mode["http_status"] == 400
    assert default_mode["error_code"] == "context_limit_exceeded"
    assert default_mode["reached_engine"] is False
    assert seen_reject == []
    # Compaction mode preserves pinned fact and returns 200
    comp = res["metrics"]["compaction_mode"]
    assert comp["http_status"] == 200
    assert comp["pinned_fact_preserved"] is True
    assert comp["compaction_logged"] is True
    # Negative control: guard off must fail
    neg = res["negative_control"]
    assert neg["expected_status"] == "FAIL"
    assert neg["observed_status"] == "FAIL"
    assert neg["passed"] is True
    # Ensure source no longer uses x_prompt_tokens shortcut
    src = (SCRIPTS_DIR / "run_gate_checks.py").read_text(encoding="utf-8")
    assert "x_prompt_tokens" not in src


def test_d10_g6_fails_honestly_when_gateway_misses_guard() -> None:
    from scripts import run_gate_checks as rgc

    seen: list[dict[str, Any]] = []
    unguarded = _make_contract_gateway(allow_compaction=False, guard_enabled=False, seen=seen)

    res = rgc.run_g6_overflow(
        engine_url="http://127.0.0.1:8080",
        context_limit=32768,
        fake=True,
        reject_app=unguarded,
        compact_app=unguarded,
        neg_guard_off_app=unguarded,
        engine_seen_requests_reject=seen,
        engine_seen_requests_compact=seen,
    )
    assert res["status"] == "FAIL"
    assert res["metrics"]["default_mode"]["reached_engine"] is True
    assert res["reason"]


def test_d12_fingerprint_parser_canonical_hash_and_port_check() -> None:
    import socket
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    from scripts.evidence_schema import (
        assert_port_free,
        canonical_config_hash,
        parse_engine_fingerprint_compat,
    )
    from scripts import run_soak_2h as soak

    cmd = [
        "llama-server.exe",
        "-m", "path-a/model.gguf",
        "--api-key-file", "key-a.key",
        "--host", "127.0.0.1",
        "--port", "8080",
        "-c", "32768",
        "-np", "1",
        "-cram", "512",
        "-ctxcp", "8",
        "--top-k", "20",
        "--temp", "0.35",
        "--no-reasoning-preserve",
    ]
    fp = parse_engine_fingerprint_compat(
        cmd,
        props={"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1},
    )
    assert fp["cram"] == 512
    assert fp["ctxcp"] == 8
    assert fp["top_k"] == 20
    assert fp["reasoning_preserve"] is False
    assert fp["cms"]["value"] == "N/A" and fp["cms"]["reason"]
    assert fp["props_mismatch"] is False

    fp_bad = parse_engine_fingerprint_compat(
        cmd,
        props={"default_generation_settings": {"n_ctx": 4096}, "total_slots": 1},
    )
    assert fp_bad["props_mismatch"] is True

    # Hash ignores machine-specific paths/host/port/keyfile and changes on real flags
    cmd2 = ["other-llama.exe", "-m", "path-b/model.gguf", "--api-key-file", "key-b.key", "--port", "9090", *cmd[9:]]
    h1, _ = canonical_config_hash({"backend_type": "llamacpp", "engine_args": cmd, "request_defaults": {"top_k": 20}, "backend_flags": {}})
    h2, _ = canonical_config_hash({"backend_type": "llamacpp", "engine_args": cmd2, "request_defaults": {"top_k": 20}, "backend_flags": {}})
    h3, _ = canonical_config_hash({"backend_type": "llamacpp", "engine_args": cmd, "request_defaults": {"top_k": 0}, "backend_flags": {}})
    assert h1 == h2
    assert h1 != h3

    # Occupied port raises RuntimeError
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    busy_port = sock.getsockname()[1]
    try:
        with pytest.raises(RuntimeError, match=str(busy_port)):
            assert_port_free("127.0.0.1", busy_port, role="test-gateway")
    finally:
        sock.close()

    # Negative-control health check detects engine_alive=false / 503
    dead_app = FastAPI()

    @dead_app.get("/health")
    async def dead_health():
        return JSONResponse({"ok": False, "engine_alive": False, "engine_exit_code": 1}, status_code=503)

    tc = TestClient(dead_app)
    orig_get = soak.httpx.get
    try:
        soak.httpx.get = lambda url, **kw: tc.get("/health")  # type: ignore[assignment]
        ok, payload = soak._check_gateway_health("http://127.0.0.1:8787/health")
    finally:
        soak.httpx.get = orig_get  # type: ignore[assignment]
    assert ok is False
    assert payload["status_code"] == 503
    assert payload["engine_alive"] is False


def test_d10_untested_status_exits_3_not_0(tmp_path: Path) -> None:
    out = tmp_path / "g2_untested.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_gate_checks.py"),
            "--gate", "g2_ollama",
            "--url", "http://127.0.0.1:59997",
            "--out", str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["status"] == "UNTESTED"
    assert proc.returncode == 3, f"UNTESTED must exit 3 (not {proc.returncode})"


# ---------------------------------------------------------------------------
# D11: Honest G5 evaluator + bench_runner LEANLLM_GATEWAY_TOKEN & real SSE TTFT
# ---------------------------------------------------------------------------


def test_d11_g5_requires_baseline_tools_coding_tokens_and_emits_evidence(tmp_path: Path) -> None:
    from scripts import evaluate_g5_d2 as g5

    # 59 turns -> INCOMPLETE exit 2
    r59 = _valid_60_turn_run(n_turns=59)
    p59 = tmp_path / "r59.json"
    p59.write_text(json.dumps(r59), encoding="utf-8")
    proc59 = subprocess.run([sys.executable, str(SCRIPTS_DIR / "evaluate_g5_d2.py"), str(p59)], capture_output=True, text=True, check=False)
    assert proc59.returncode == 2
    assert json.loads(proc59.stdout)["status"] == "INCOMPLETE"

    # 0 tool turns -> FAIL and tool_parse_pct == {"value": "N/A", "reason": ...} (NOT 100.0)
    r_no_tools = _valid_60_turn_run(tool_turns=0)
    res_nt = g5.evaluate_g5_d2_run(r_no_tools, direct_code_passed=3, direct_code_total=4)
    assert res_nt["status"] == "FAIL"
    assert res_nt["metrics"]["tool_parse_pct"]["value"] == "N/A"
    assert res_nt["metrics"]["tool_parse_pct"]["reason"]

    # Missing direct baseline -> INCOMPLETE (never PASS)
    r_ok = _valid_60_turn_run()
    res_no_base = g5.evaluate_g5_d2_run(r_ok)
    assert res_no_base["status"] == "INCOMPLETE"

    # Final prompt < 26K -> FAIL
    r_short_ctx = _valid_60_turn_run(final_prompt_tokens=20000)
    assert g5.evaluate_g5_d2_run(r_short_ctx, direct_code_passed=3, direct_code_total=4)["status"] == "FAIL"

    # Total output < 5000 -> FAIL
    r_low_out = _valid_60_turn_run(completion_per_turn=50)
    assert g5.evaluate_g5_d2_run(r_low_out, direct_code_passed=3, direct_code_total=4)["status"] == "FAIL"

    # Errored turn -> FAIL
    r_err = _valid_60_turn_run()
    r_err["turns"][10]["turn_status"] = "error"
    assert g5.evaluate_g5_d2_run(r_err, direct_code_passed=3, direct_code_total=4)["status"] == "FAIL"

    # Coding worse than direct -> FAIL
    r_worse = _valid_60_turn_run(code_passed_n=2)
    assert g5.evaluate_g5_d2_run(r_worse, direct_code_passed=3, direct_code_total=4)["status"] == "FAIL"

    # Full valid run + baseline file -> PASS with gate-evidence-v1, no manual --config-hash override
    p_ok = tmp_path / "r_ok.json"
    p_base = tmp_path / "baseline.json"
    p_ok.write_text(json.dumps(r_ok), encoding="utf-8")
    p_base.write_text(
        json.dumps({"run_type": "g5_direct_baseline", "code_passed": 3, "code_total": 4, "config_hash": "0123456789abcdef"}),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "evaluate_g5_d2.py"), str(p_ok), "--direct-baseline", str(p_base)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    ev = json.loads(proc_ok.stdout)
    assert ev["schema_version"] == "gate-evidence-v1"
    assert ev["gate"] == "G5"
    assert ev["status"] == "PASS"
    assert ev["config_hash"] == "0123456789abcdef"
    assert ev["commit"] and ev["commit"] != "unknown"
    assert len(ev["raw_files"]) >= 2
    assert all(len(rf["sha256"]) == 64 and rf["bytes"] > 0 for rf in ev["raw_files"])
    assert ev["negative_control"]["passed"] is True

    # Manual --config-hash override must NOT exist; --expected-config-hash mismatch -> FAIL
    proc_bad_override = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "evaluate_g5_d2.py"), str(p_ok), "--config-hash", "deadbeefdeadbeef"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_override.returncode != 0

    proc_mismatch = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "evaluate_g5_d2.py"),
            str(p_ok),
            "--direct-baseline", str(p_base),
            "--expected-config-hash", "deadbeefdeadbeef",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_mismatch.returncode == 1
    assert json.loads(proc_mismatch.stdout)["status"] == "FAIL"


def test_d11_bench_runner_uses_gateway_token_and_real_sse_ttft() -> None:
    br_src = (SCRIPTS_DIR / "bench_runner.py").read_text(encoding="utf-8")
    assert "LEANLLM_API_KEY" not in br_src
    assert "LEANLLM_GATEWAY_TOKEN" in br_src

    from scripts import bench_runner as br

    class DelayedSSEStream(httpx.SyncByteStream):
        def __iter__(self):
            # Role-only empty chunk immediately
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            time.sleep(0.18)
            # First real token arrives after 180ms (using `reasoning` field)
            yield b'data: {"choices":[{"delta":{"reasoning":"hi"}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            yield b"data: [DONE]\n\n"

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=DelayedSSEStream(), headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = br._stream_completion(client, "http://mock/v1/chat/completions", {"messages": []}, {})
    assert res["ttft_ms"] is not None and res["ttft_ms"] >= 140.0, f"TTFT measured role-only frame: {res['ttft_ms']}"


# ---------------------------------------------------------------------------
# D12: Truthful soak fingerprint & fail-hard freeze_config & verify_live_gates
# ---------------------------------------------------------------------------


def test_d12_soak_has_no_hardcoded_cram0_or_topk0_mismatch() -> None:
    soak_src = (SCRIPTS_DIR / "run_soak_2h.py").read_text(encoding="utf-8")
    assert '"cram": 0' not in soak_src
    assert '"ctxcp": 0' not in soak_src
    assert '"--top-k", "0"' not in soak_src


def test_d12_freeze_config_fails_hard_when_any_experiment_missing_or_invalid(tmp_path: Path) -> None:
    out_file = tmp_path / "frozen.json"
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    # 0 files -> exit 1, NO output file written
    p0 = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_dir), "--out", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p0.returncode == 1
    assert not out_file.exists()

    # Write 3 of 4 files -> still exit 1, NO output file written
    names = [
        ("phase2_t1_cram.json", "t1_cram", "cram512", "cram0"),
        ("phase2_t2_preserve.json", "t2_preserve", "no_preserve", "preserve_on"),
        ("phase2_t3_budget.json", "t3_budget", "budget256", "budget1024"),
        ("phase2_t4_sampling.json", "t4_sampling", "topk0_old", "topk20_card"),
    ]
    for fname, exp, aa, ab in names[:3]:
        (log_dir / fname).write_text(json.dumps(_valid_experiment_json(exp, aa, ab)), encoding="utf-8")

    p3 = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_dir), "--out", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 1
    assert not out_file.exists()

    # 4th file with < 3 pairs -> exit 1
    (log_dir / names[3][0]).write_text(json.dumps(_valid_experiment_json(names[3][1], names[3][2], names[3][3], pairs=2)), encoding="utf-8")
    p_short = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_dir), "--out", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_short.returncode == 1
    assert not out_file.exists()

    # 4th file valid with "N/A" summary field -> exit 1
    bad_na = _valid_experiment_json(names[3][1], names[3][2], names[3][3], pairs=3)
    bad_na["arm_b"]["summary"]["tool_parsed_total"] = "N/A"
    (log_dir / names[3][0]).write_text(json.dumps(bad_na), encoding="utf-8")
    p_na = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_dir), "--out", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_na.returncode == 1
    assert not out_file.exists()

    # All 4 valid -> exit 0 and records SHA-256 + pairs for each file
    (log_dir / names[3][0]).write_text(json.dumps(_valid_experiment_json(names[3][1], names[3][2], names[3][3], pairs=3)), encoding="utf-8")
    p4 = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_dir), "--out", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p4.returncode == 0, p4.stderr
    manifest = json.loads(out_file.read_text(encoding="utf-8"))
    for _, exp, _, _ in names:
        assert exp in manifest["experiments"]
        assert len(manifest["experiments"][exp]["sha256"]) == 64
        assert manifest["experiments"][exp]["pairs"] == 3


def test_d12_verify_live_gates_uses_frozen_config_and_status_enum() -> None:
    src = (SCRIPTS_DIR / "verify_live_gates.py").read_text(encoding="utf-8")
    assert "frozen_v010" in src or "resolve_frozen_config_path" in src
    assert "config_hash" in src
    assert "allow-unfrozen" in src
    assert "gate-evidence-v1" in src


# ---------------------------------------------------------------------------
# D13: Honest Phase 2 tuning (20-24 turns >=20K tok, code_max_tokens=budget+1024,
#      alternating pairs, streaming TTFT, winner carry-forward)
# ---------------------------------------------------------------------------


def test_d13_phase2_tuning_session_budget_carry_forward_and_pair_order(tmp_path: Path) -> None:
    from scripts import run_phase2_tuning as p2

    # Dry-run verifies session length 20-24 turns reaching >= 20K prompt tokens
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "run_phase2_tuning.py"), "--exp", "t3_budget", "--pairs", "3", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"dry-run failed: {proc.stderr}"
    plan = json.loads(proc.stdout)
    assert 20 <= plan["session_turns"] <= 24
    assert plan["peak_approx_prompt_tokens"] >= 20000
    assert plan["pair_order"] == ["A1", "B1", "A2", "B2", "A3", "B3"]
    assert plan["arm_a"]["code_max_tokens"] == 256 + 1024
    assert plan["arm_b"]["code_max_tokens"] == 1024 + 1024

    # Fake backend verifies full execution & winner carry-forward into next experiment
    log_dir = tmp_path / "p2logs"
    log_dir.mkdir()
    p_t1 = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_phase2_tuning.py"),
            "--exp", "t1_cram",
            "--pairs", "3",
            "--log-dir", str(log_dir),
            "--fake-backend",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_t1.returncode == 0, p_t1.stderr
    t1_data = json.loads((log_dir / "phase2_t1_cram.json").read_text(encoding="utf-8"))
    assert t1_data["schema_version"] == "run-record-v1"
    assert t1_data["pair_order"] == ["A1", "B1", "A2", "B2", "A3", "B3"]
    assert t1_data["config_hash"]
    assert t1_data["winner_config_hash"]

    p_t2 = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_phase2_tuning.py"),
            "--exp", "t2_preserve",
            "--pairs", "3",
            "--log-dir", str(log_dir),
            "--fake-backend",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_t2.returncode == 0, p_t2.stderr
    t2_data = json.loads((log_dir / "phase2_t2_preserve.json").read_text(encoding="utf-8"))
    assert t2_data["carried_from_config_hash"] == t1_data["winner_config_hash"]
    assert p2.build_tuning_code_max_tokens(1024) == 2048
    assert p2.build_tuning_code_max_tokens(256) == 1280


# ---------------------------------------------------------------------------
# D14: Clean PowerShell scripts (PSScriptRoot, .venv relative, no personal paths,
#      LASTEXITCODE check after every step, no --fake-backend default for G6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("script_name", ["run_phase2_all.ps1", "run_release_gates_tomorrow.ps1"])
def test_d14_ps1_scripts_clean_and_check_exitcode(script_name: str) -> None:
    text = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    assert "$PSScriptRoot" in text
    assert ".venv\\Scripts\\python.exe" in text or ".venv" in text
    assert "Push-Location" in text and "Pop-Location" in text
    assert "C:\\Users\\" not in text
    assert "Desktop\\" not in text
    assert "D:\\leanllm-logs\\LeanLLM" not in text
    assert not re.search(r"@(?:gmail|outlook|yahoo|hotmail)\.", text, re.IGNORECASE)
    # Every `& $PythonExe` or `.\scripts\` invocation must be followed promptly by `$LASTEXITCODE` check
    lines = text.splitlines()
    inv_indices = [
        i for i, ln in enumerate(lines)
        if re.match(r"^\s*(?:&\s+\$PythonExe|\.\\scripts\\|&\s+\(Join-Path\s+\$PSScriptRoot)", ln)
    ]
    assert inv_indices, f"Expected native script invocations in {script_name}"
    for idx in inv_indices:
        window = "\n".join(lines[idx : idx + 4])
        assert "$LASTEXITCODE" in window, f"{script_name}:{idx+1} missing $LASTEXITCODE check after: {lines[idx]}"

    if script_name == "run_release_gates_tomorrow.ps1":
        assert "--fake-backend" not in text
        assert "evaluate_g5_d2.py" in text
        assert "G8" in text


# ---------------------------------------------------------------------------
# W4-BUG-1: freeze_config & run_phase2_tuning derive lora_enabled truthfully
# ---------------------------------------------------------------------------


def _w4_experiment_json(
    exp: str,
    arm_a_name: str,
    arm_b_name: str,
    *,
    lora_enabled: bool | None = True,
    summary_a_override: dict[str, Any] | None = None,
    summary_b_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = _valid_experiment_json(exp, arm_a_name, arm_b_name, pairs=3)
    if summary_a_override:
        data["arm_a"]["summary"].update(summary_a_override)
    if summary_b_override:
        data["arm_b"]["summary"].update(summary_b_override)
    if lora_enabled is not None:
        data["backend_flags"] = {
            "allow_compaction": False,
            "allow_nonstream_retry": False,
            "context_limit_override": None,
            "lora_enabled": lora_enabled,
            "request_timeout_s": 600.0,
        }
        data["fingerprint"] = {"lora_enabled": lora_enabled}
        data["arm_a"]["fingerprint"] = {"lora_enabled": lora_enabled}
        data["arm_b"]["fingerprint"] = {"lora_enabled": lora_enabled}
    else:
        data.pop("backend_flags", None)
        data.pop("fingerprint", None)
        data["arm_a"].pop("fingerprint", None)
        data["arm_b"].pop("fingerprint", None)
    return data


def _write_w4_winning_set(log_dir: Path, *, lora_map: dict[str, bool | None]) -> None:
    specs = [
        ("phase2_t1_cram.json", "t1_cram", "cram512", "cram0",
         {"median_ttft_p95_ms": 12578.3, "median_mean_cache_n": 11250.0},
         {"median_ttft_p95_ms": 11264.0, "median_mean_cache_n": 11222.4}),
        ("phase2_t2_preserve.json", "t2_preserve", "no_preserve", "preserve_on",
         {"median_mean_cache_n": 11197.0, "vram_peak_max_mb": 4421.0},
         {"median_mean_cache_n": 11286.3, "vram_peak_max_mb": 4421.0}),
        ("phase2_t3_budget.json", "t3_budget", "budget256", "budget1024",
         {"code_passed_total": 9, "median_ttft_p95_ms": 12984.9},
         {"code_passed_total": 8, "median_ttft_p95_ms": 12205.9}),
        ("phase2_t4_sampling.json", "t4_sampling", "topk0_old", "topk20_card",
         {"tool_parsed_total": 9, "code_passed_total": 9},
         {"tool_parsed_total": 9, "code_passed_total": 9}),
    ]
    for fname, exp, aa, ab, ov_a, ov_b in specs:
        (log_dir / fname).write_text(
            json.dumps(_w4_experiment_json(exp, aa, ab, lora_enabled=lora_map[exp], summary_a_override=ov_a, summary_b_override=ov_b)),
            encoding="utf-8",
        )


def test_w4_freeze_derives_lora_enabled_and_matches_cli_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from leanllm.cli import main as cli_main

    log_dir = tmp_path / "w4_logs"
    log_dir.mkdir()
    out_file = tmp_path / "frozen_v010.json"
    _write_w4_winning_set(
        log_dir,
        lora_map={"t1_cram": True, "t2_preserve": True, "t3_budget": True, "t4_sampling": True},
    )

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_dir), "--out", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads(out_file.read_text(encoding="utf-8"))
    assert manifest["backend_flags"]["lora_enabled"] is True
    assert manifest["config_hash"] == "41b7651d5e712be3"

    rc = cli_main([
        "run",
        "--model", "m.gguf",
        "--lora", "l.gguf",
        "--frozen-config", str(out_file),
        "--local-config", str(tmp_path / "missing_local.json"),
        "--dry-run",
    ])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["config_hash"] == manifest["config_hash"]


def test_w4_freeze_fails_hard_on_lora_disagreement_or_missing_without_flag(tmp_path: Path) -> None:
    # 1. Disagreement across experiments -> exit 1, no output written
    log_dis = tmp_path / "disagree"
    log_dis.mkdir()
    out_dis = tmp_path / "out_dis.json"
    _write_w4_winning_set(
        log_dis,
        lora_map={"t1_cram": True, "t2_preserve": False, "t3_budget": True, "t4_sampling": True},
    )
    p_dis = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_dis), "--out", str(out_dis)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_dis.returncode == 1
    assert not out_dis.exists()

    # 2. Missing lora_enabled across legacy files without explicit flag -> exit 1, no output written
    log_miss = tmp_path / "missing"
    log_miss.mkdir()
    out_miss = tmp_path / "out_miss.json"
    _write_w4_winning_set(
        log_miss,
        lora_map={"t1_cram": None, "t2_preserve": None, "t3_budget": None, "t4_sampling": None},
    )
    p_miss = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "freeze_config.py"), "--log-dir", str(log_miss), "--out", str(out_miss)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_miss.returncode == 1
    assert not out_miss.exists()

    # 3. Legacy files + explicit --lora-enabled -> exit 0, hash == 41b7651d5e712be3
    p_exp = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "freeze_config.py"),
            "--log-dir", str(log_miss),
            "--out", str(out_miss),
            "--lora-enabled",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_exp.returncode == 0, p_exp.stderr
    m_exp = json.loads(out_miss.read_text(encoding="utf-8"))
    assert m_exp["backend_flags"]["lora_enabled"] is True
    assert m_exp["config_hash"] == "41b7651d5e712be3"

    # 4. Experiments record lora_enabled=True + conflicting --no-lora-enabled -> exit 1
    log_conf = tmp_path / "conflict"
    log_conf.mkdir()
    out_conf = tmp_path / "out_conf.json"
    _write_w4_winning_set(
        log_conf,
        lora_map={"t1_cram": True, "t2_preserve": True, "t3_budget": True, "t4_sampling": True},
    )
    p_conf = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "freeze_config.py"),
            "--log-dir", str(log_conf),
            "--out", str(out_conf),
            "--no-lora-enabled",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_conf.returncode == 1
    assert not out_conf.exists()


def test_w4_tuning_stamps_lora_enabled_in_fp_backend_flags_and_hash(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from leanllm.cli import main as cli_main

    log_dir = tmp_path / "tune_lora"
    log_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_phase2_tuning.py"),
            "--exp", "t1_cram",
            "--pairs", "3",
            "--log-dir", str(log_dir),
            "--fake-backend",
            "--lora", "fake-lora.gguf",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads((log_dir / "phase2_t1_cram.json").read_text(encoding="utf-8"))
    assert data["backend_flags"]["lora_enabled"] is True
    assert data["arm_a"]["backend_flags"]["lora_enabled"] is True
    assert data["arm_b"]["backend_flags"]["lora_enabled"] is True
    assert data["arm_a"]["fingerprint"]["lora_enabled"] is True
    assert data["arm_b"]["fingerprint"]["lora_enabled"] is True

    winner_cram = 512 if data["winner_arm"] == "arm_a" else 0
    rc = cli_main([
        "run",
        "--model", "m.gguf",
        "--lora", "fake-lora.gguf",
        "--ignore-frozen",
        "--cache-ram", str(winner_cram),
        "--dry-run",
    ])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert data["winner_config_hash"] == dry["config_hash"]


# ---------------------------------------------------------------------------
# W5: run_g2_ollama over real loopback TCP sockets (no closed event-loop pool)
# ---------------------------------------------------------------------------


def test_w5_g2_ollama_live_loopback_socket() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from scripts import run_gate_checks as rgc

    class _FakeOllamaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/tags":
                self._send_json({"models": [{"name": "smollm2:135m"}]})
            elif self.path == "/api/ps":
                self._send_json({"models": [{"name": "smollm2:135m", "model": "smollm2:135m", "context_length": 8192}]})
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_body()
            if self.path == "/api/show":
                self._send_json({"parameters": "num_ctx 8192", "model_info": {"llama.context_length": 8192}})
            elif self.path == "/v1/chat/completions":
                self._send_json({
                    "id": "chatcmpl-loop",
                    "object": "chat.completion",
                    "model": body.get("model", "smollm2:135m"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                })
            elif self.path == "/api/chat":
                if body.get("stream", True):
                    ndjson = (
                        json.dumps({"model": body.get("model", "smollm2:135m"), "message": {"role": "assistant", "content": "OK"}, "done": True})
                        + "\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Content-Length", str(len(ndjson)))
                    self.end_headers()
                    self.wfile.write(ndjson)
                else:
                    self._send_json({"model": body.get("model", "smollm2:135m"), "message": {"role": "assistant", "content": "OK"}, "done": True})
            elif self.path == "/api/generate":
                if body.get("stream", True):
                    ndjson = (
                        json.dumps({"model": body.get("model", "smollm2:135m"), "response": "OK", "done": True})
                        + "\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Content-Length", str(len(ndjson)))
                    self.end_headers()
                    self.wfile.write(ndjson)
                else:
                    self._send_json({"model": body.get("model", "smollm2:135m"), "response": "OK", "done": True})
            else:
                self._send_json({"error": "not found"}, status=404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = rgc.run_g2_ollama(ollama_url=f"http://127.0.0.1:{port}", fake=False)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    assert res["status"] == "PASS", res
    assert res["metrics"]["model_tested"] == "smollm2:135m"
    assert res["checks"] == {
        "tags_200": True,
        "v1_no_token_401": True,
        "v1_chat_200": True,
        "native_api_chat_200": True,
    }


# ---------------------------------------------------------------------------
# W5-G5-TOOLHIST: live session history preserves structured tool_calls + warmup uses target
# ---------------------------------------------------------------------------


def test_w5_g5_live_history_commits_tool_calls_and_warmup_uses_target(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from scripts import bench_runner as br

    seen_urls: list[str] = []
    seen_auths: list[str | None] = []
    turn_11_messages: list[dict[str, Any]] = []
    chat_call_idx = 0

    def fake_send(self: httpx.Client, request: httpx.Request, *args: Any, **kwargs: Any) -> httpx.Response:
        nonlocal chat_call_idx
        req = request
        seen_urls.append(str(req.url))
        seen_auths.append(req.headers.get("authorization"))
        if req.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "config_hash": "0123456789abcdef"}, request=req)
        if req.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1}, request=req)
        if req.url.path == "/api/runs/start":
            return httpx.Response(200, json={"run_id": "20261225T000000Z-w5-test"}, request=req)
        if req.url.path.endswith("/grade"):
            return httpx.Response(200, json={"ok": True}, request=req)
        if req.url.path.endswith("/finish"):
            return httpx.Response(200, json={"run_id": "20261225T000000Z-w5-test", "status": "finished", "summary": {}}, request=req)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content)
            chat_call_idx += 1
            # Call 1 is warmup; call 11 is turn 10 (tool turn); call 12 is turn 11
            if chat_call_idx == 11:
                events = [
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_t10", "type": "function", "function": {"name": "search_logs", "arguments": '{"pattern":"turn_10","min_severity":"INFO","max_results":10}'}}]}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 2000, "completion_tokens": 18}},
                ]
            else:
                if chat_call_idx == 12:
                    turn_11_messages.extend(body.get("messages") or [])
                events = [
                    {"choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 2000, "completion_tokens": 4}},
                ]
            sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"}, request=req)
        return httpx.Response(404, request=req)

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    monkeypatch.setenv("LEANLLM_GATEWAY_TOKEN", "gw-tok-w5")

    args = br.build_arg_parser().parse_args([
        "--bridge-url", "http://127.0.0.1:8787",
        "--label", "w5-toolhist",
        "--suite", "long_session",
        "--turns", "11",
        "--warmup", "1",
        "--session-history-mode", "live",
        "--out-json", str(tmp_path / "out.json"),
    ])
    br.run_benchmark(args)

    # 1. Warmup (first /v1/chat/completions) MUST hit gateway :8787 with gateway bearer token (NOT :8080 unauth!)
    chat_hits = [(u, a) for u, a in zip(seen_urls, seen_auths) if u.endswith("/v1/chat/completions")]
    assert chat_hits[0] == ("http://127.0.0.1:8787/v1/chat/completions", "Bearer gw-tok-w5")

    # 2. Turn 11 history MUST contain real assistant tool_calls + matching role=tool message,
    #    and MUST NOT contain fake plain-text "Called search_logs for turn_10."
    assert all("Called search_logs for turn_10." not in str(m.get("content") or "") for m in turn_11_messages)
    asst_tc = [m for m in turn_11_messages if m.get("role") == "assistant" and m.get("tool_calls")]
    tool_res = [m for m in turn_11_messages if m.get("role") == "tool" and m.get("tool_call_id") == "call_t10"]
    assert len(asst_tc) == 1
    assert asst_tc[0]["tool_calls"][0]["function"]["name"] == "search_logs"
    assert len(tool_res) == 1


def test_w5_g5_maybe_compact_never_orphans_tool_at_min_keep_boundary() -> None:
    from scripts import bench_tasks as bt

    def _assert_no_orphan_tools(history: list[dict[str, Any]]) -> None:
        if history:
            assert history[0].get("role") != "tool", f"orphaned tool at history[0]: {history[0]}"
        seen_tc_ids: set[str] = set()
        for msg in history:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    if tc.get("id"):
                        seen_tc_ids.add(str(tc["id"]))
            elif msg.get("role") == "tool":
                assert str(msg.get("tool_call_id")) in seen_tc_ids, f"orphaned tool msg: {msg}"

    # Case 1: tool pair straddles min_keep boundary (len=5, keep_recent=3 -> len-min_keep == 2)
    # Tail exceeds target_tok=max(512, ...) so the primary loop actually pops user+assistant(tool_calls).
    mgr1 = bt.SessionContextManager(
        system_prompt="sys",
        compact_at_tokens=800,
        compact_strategy="drop_oldest",
        keep_recent_messages=3,
    )
    mgr1.commit_tool_turn(
        {"role": "user", "content": "call tool " + ("x" * 1600)},
        [{"id": "tc_1", "type": "function", "function": {"name": "search_logs", "arguments": '{"q":"a"}'}}],
        '{"ok": true}',
        turn_idx=1,
    )
    mgr1.commit_turn({"role": "user", "content": "follow up " + ("f" * 1600)}, "done")
    # len(mgr1.history) == 5: [user, assistant(tool_calls), tool, user, assistant]
    assert len(mgr1.history) == 5
    mgr1.maybe_compact({"role": "user", "content": "next"}, turn_idx=3)
    _assert_no_orphan_tools(mgr1.history)

    # Case 2: safety fallback loop pops user+assistant(tool_calls) leaving [tool, user] at len==2
    mgr2 = bt.SessionContextManager(
        system_prompt="sys",
        compact_at_tokens=200,
        compact_strategy="drop_oldest",
        keep_recent_messages=10,
    )
    mgr2.history = [
        {"role": "assistant", "content": "huge " + ("y" * 2000), "tool_calls": [{"id": "tc_2", "type": "function", "function": {"name": "search_logs", "arguments": '{"q":"b"}'}}]},
        {"role": "tool", "tool_call_id": "tc_2", "content": '{"matches": ["ok"]}'},
        {"role": "user", "content": "tail"},
    ]
    # Fallback pops assistant(tool_calls) -> len==2: [tool, user]; drain MUST remove orphaned tool too.
    mgr2.maybe_compact({"role": "user", "content": "final"}, turn_idx=3)
    _assert_no_orphan_tools(mgr2.history)
