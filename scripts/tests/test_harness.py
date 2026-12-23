"""Unit tests for LeanLLM-6GB harness (P7, P9, P10, P14, P17) — zero GPU / zero network."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts import bench_runner as br
from scripts import bench_tasks as bt
from scripts import kaggle_q8_baseline as kg
from server.metrics_core import read_baseline_quant_loss


def _sse_bytes(events: list[dict[str, Any]], *, include_done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(e)}\n\n" for e in events]
    if include_done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


# ---------------------------------------------------------------------------
# P7: 8K / 16K / 28K context builders, legacy long_4k note, 50+ turn session
# ---------------------------------------------------------------------------

def test_legacy_long_4k_calibration_constant() -> None:
    doc = br._build_long_document("target_token_tag", "DELTA-4917")
    assert len(doc) == bt.LEGACY_LONG_4K_CHARS
    assert bt.LEGACY_LONG_4K_MEASURED_TOKENS == 6294
    est = bt.estimate_tokens(doc, kind="code")
    assert 6000 <= est <= 6600


@pytest.mark.parametrize("tier,target", [("8k", 8192), ("16k", 16384), ("28k", 28672)])
def test_long_tier_context_sizes_and_needles(tier: str, target: int) -> None:
    cases = bt.build_long_tier_cases(tier)
    assert len(cases) == 2
    for c in cases:
        content = c["messages"][0]["content"]
        est = bt.estimate_tokens(content, kind="code") + bt.TEMPLATE_OVERHEAD_TOKENS
        assert int(target * 0.92) <= est <= int(target * 1.05), f"{tier} est={est} vs target={target}"
        assert c["target_context_tokens"] == target
        assert c["approx_prompt_tokens"] == est
    # Single needle is literally embedded; multihop embeds both halves whose sum matches check_contains
    assert cases[0]["check_contains"] in cases[0]["messages"][0]["content"]
    assert cases[1]["task_name"].startswith(f"multihop_{tier}_")
    assert int(cases[1]["check_contains"]) > 0


def test_long_session_grows_to_approx_28k_over_54_turns() -> None:
    sys_p, pinned, steps = bt.build_long_session_plan(54, session_max_tokens=28672)
    assert len(steps) == 54
    assert len(pinned) >= 4
    mgr = bt.SessionContextManager(system_prompt=sys_p, pinned_facts=pinned, compact_at_tokens=0)
    peak = 0
    tool_turns = 0
    recall_turns = 0
    for s in steps:
        msgs, evt = mgr.maybe_compact(s["user_msg"], turn_idx=s["turn_idx"])
        assert evt is None
        peak = max(peak, bt.estimate_messages_tokens(msgs))
        if s.get("expect_tool"):
            tool_turns += 1
        if s["category"].startswith("session_recall"):
            recall_turns += 1
        mgr.commit_turn(s["user_msg"], s["deterministic_reply"])
    # Should realistically accumulate ~20K..30K tokens (headroom inside -c 32768)
    assert 19000 <= peak <= 30000, f"Unexpected long_session peak={peak}"
    assert tool_turns >= 5
    assert recall_turns >= 4


# ---------------------------------------------------------------------------
# P9: finish_reason capture (SSE + non-streaming), reasoning vs content, truncation
# ---------------------------------------------------------------------------

def test_stream_completion_captures_finish_reason_reasoning_and_usage() -> None:
    sse = _sse_bytes([
        {"choices": [{"delta": {"reasoning_content": "Let me think carefully. "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "323"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 24, "completion_tokens": 12}, "timings": {"cache_n": 10, "prompt_n": 14, "predicted_n": 12}},
    ])

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = br._stream_completion(client, "http://mock/v1/chat/completions", {"messages": []}, {})
    assert res["finish_reason"] == "stop"
    assert res["text"] == "323"
    assert res["content_chars"] == 3
    assert res["reasoning_chars"] == len("Let me think carefully. ")
    assert res["reported_prompt_tokens"] == 24
    assert res["cache_n"] == 10
    assert res["prompt_n"] == 14
    assert res["truncated"] is False


def test_stream_completion_detects_empty_content_with_reasoning_and_length() -> None:
    sse = _sse_bytes([
        {"choices": [{"delta": {"reasoning_content": "step 1 step 2 step 3"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"cache_n": 0, "prompt_n": 50, "predicted_n": 32}},
    ])

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = br._stream_completion(client, "http://mock/v1/chat/completions", {"messages": []}, {})
    assert res["finish_reason"] == "length"
    assert res["content_chars"] == 0
    assert res["reasoning_chars"] > 0
    assert res["reported_prompt_tokens"] == 50
    assert res["truncated"] is True
    assert res["truncation_reason"] == "length_and_empty_content_with_reasoning"


def test_non_stream_completion_parses_inline_think_tags_and_tool_calls() -> None:
    payload = {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": "<think>Need to call tool</think>",
                "tool_calls": [{"function": {"name": "record_metric", "arguments": '{"metric":"decode_tps","value":16.5}'}}],
            },
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        "timings": {"cache_n": 40, "prompt_n": 60, "prompt_ms": 120.5},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["stream"] is False
        assert "stream_options" not in body
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = br._non_stream_completion(client, "http://mock/v1/chat/completions", {"messages": []}, {})
    assert res["finish_reason"] == "tool_calls"
    assert res["text"] == ""
    assert res["reasoning_chars"] == len("Need to call tool")
    assert len(res["tool_calls"]) == 1
    assert res["truncated"] is False  # tool_calls present!
    assert res["reported_prompt_tokens"] == 100


# ---------------------------------------------------------------------------
# P9: EXACTLY one automatic retry logging both attempts honestly
# ---------------------------------------------------------------------------

def test_single_retry_recovers_and_logs_both_attempts() -> None:
    calls: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        calls.append(body)
        if len(calls) == 1:
            sse = _sse_bytes([
                {"choices": [{"delta": {"reasoning_content": "thinking forever..."}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"cache_n": 0, "prompt_n": 30}},
            ])
        else:
            sse = _sse_bytes([
                {"choices": [{"delta": {"content": '{"gpu":"RTX3050","vram_mb":6144}'}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": {"cache_n": 20, "prompt_n": 10}},
            ])
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    case = {"task_name": "json_ridge", "category": "short_json", "max_tokens": 48, "check_json_key": ("vram_mb", 6144)}
    graded: list[tuple[int, bool]] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = br._run_turn_with_single_retry(
            client,
            "http://mock/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 48},
            {},
            case,
            stream=True,
            enable_retry=True,
            retry_max_tokens=512,
            retry_keep_thinking=False,
            weakened_meta={},
            on_attempt=lambda att, will_retry: graded.append((att["attempt"], will_retry)),
        )
    assert len(calls) == 2
    assert calls[1]["max_tokens"] > 48
    assert calls[1]["chat_template_kwargs"]["enable_thinking"] is False
    assert out["retry_count"] == 1
    assert out["attempt1_truncated"] is True
    assert out["retry_recovered"] is True
    assert out["retry_task_recovered"] is True
    assert len(out["attempts"]) == 2
    assert out["attempts"][0]["truncated"] is True
    assert out["attempts"][1]["truncated"] is False
    assert graded == [(1, True), (2, False)]


def test_retry_capped_at_exactly_one_even_when_still_truncated() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        sse = _sse_bytes([
            {"choices": [{"delta": {"reasoning_content": "still thinking"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"cache_n": 0, "prompt_n": 20}},
        ])
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    case = {"task_name": "arith_17x19", "category": "short_math", "max_tokens": 32, "check_contains": "323"}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = br._run_turn_with_single_retry(
            client,
            "http://mock/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
            {},
            case,
            stream=True,
            enable_retry=True,
            retry_max_tokens=512,
            retry_keep_thinking=False,
            weakened_meta={},
        )
    assert calls == 2
    assert out["retry_count"] == 1
    assert out["final"]["truncated"] is True
    assert out["retry_recovered"] is False


def test_weakened_max_tokens_16_does_not_retry_bump() -> None:
    calls: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(json.loads(req.content))
        sse = _sse_bytes([{"choices": [{"delta": {"content": "def f"}, "finish_reason": "length"}]}])
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    case = {"task_name": "json_slo_report", "category": "hard_json", "max_tokens": 192, "check_contains": "tight"}
    payload, wmeta = bt.apply_weakened_config(
        {"model": "qwen4", "messages": [{"role": "user", "content": "x"}], "max_tokens": 192},
        case,
        "max_tokens_16",
    )
    assert payload["max_tokens"] == 16
    assert wmeta["disable_retry_bump"] is True
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = br._run_turn_with_single_retry(
            client, "http://mock/v1/chat/completions", payload, {}, case,
            stream=True, enable_retry=True, retry_max_tokens=1024, retry_keep_thinking=False, weakened_meta=wmeta,
        )
    assert len(calls) == 1
    assert out["retry_count"] == 0


# ---------------------------------------------------------------------------
# P4 / P9: Strict separation of tool_parsed vs json_parsed
# ---------------------------------------------------------------------------

def test_tool_parsed_strictly_separated_from_json_ridge() -> None:
    json_case = {"task_name": "json_ridge", "check_json_key": ("vram_mb", 6144)}
    det_ok = bt.evaluate_turn_detail(json_case, '{"gpu":"RTX3050","vram_mb":6144}', [])
    assert det_ok["tool_parsed"] is None
    assert det_ok["json_parsed"] is True
    assert det_ok["task_passed"] is True

    det_bad = bt.evaluate_turn_detail(json_case, "not json at all", [])
    assert det_bad["tool_parsed"] is None
    assert det_bad["json_parsed"] is False
    assert det_bad["task_passed"] is False

    # Wrapper preserves None for tool_parsed
    assert br._evaluate_turn(json_case, '{"vram_mb":6144}', []) == (None, True)

    tool_case = {"task_name": "tool_record_metric", "expect_tool": "record_metric", "expect_tool_val": 16.5}
    det_tool_ok = bt.evaluate_turn_detail(tool_case, "", [{"function": {"name": "record_metric", "arguments": '{"metric":"decode_tps","value":16.5}'}}])
    assert det_tool_ok["tool_parsed"] is True
    assert det_tool_ok["json_parsed"] is None
    assert det_tool_ok["task_passed"] is True

    det_text_fallback = bt.evaluate_turn_detail(tool_case, "<tool_call>record_metric</tool_call>", [])
    assert det_text_fallback["tool_parsed"] is False
    assert det_text_fallback["task_passed"] is False


# ---------------------------------------------------------------------------
# P10: Harder discriminating tasks & weakened-config profiles
# ---------------------------------------------------------------------------

def test_hard_task_suite_graders_accept_good_and_reject_bad() -> None:
    tasks = {c["task_name"]: c for c in bt.build_hard_task_cases()}
    assert len(tasks) == 10

    # Strict multi-constraint JSON
    slo_good = json.dumps({
        "model": "qwen4-35b-a3b",
        "kv_matched": True,
        "vram_headroom_mb": 1224,
        "status": "tight",
        "flags": ["-fa on", "-ctk q8_0", "-ctv q8_0"],
    })
    assert bt.evaluate_turn_detail(tasks["json_slo_report"], slo_good, [])["task_passed"] is True
    assert bt.evaluate_turn_detail(tasks["json_slo_report"], f"```json\n{slo_good}\n```", [])["task_passed"] is False

    # Multi-arg tool call with strict bool/int/enum checks
    good_tc = [{"function": {"name": "edit_config", "arguments": json.dumps({"path": "configs/launch.json", "kv_type": "q8_0", "ctx_size": 32768, "dry_run": True})}}]
    bad_tc = [{"function": {"name": "edit_config", "arguments": json.dumps({"path": "configs/launch.json", "kv_type": "q8_0", "ctx_size": 32768, "dry_run": "true"})}}]
    assert bt.evaluate_turn_detail(tasks["tool_edit_config"], "", good_tc)["task_passed"] is True
    assert bt.evaluate_turn_detail(tasks["tool_edit_config"], "", bad_tc)["task_passed"] is False

    # Executable code refactor test
    refactor_ok = (
        "```python\n"
        "def summarize_latencies(samples, limit_ms):\n"
        "    if not samples:\n"
        "        return {'count': 0, 'max_ms': None, 'over_limit': 0, 'mean_ms': None}\n"
        "    return {\n"
        "        'count': len(samples),\n"
        "        'max_ms': max(samples),\n"
        "        'over_limit': sum(1 for x in samples if x > limit_ms),\n"
        "        'mean_ms': round(sum(samples) / len(samples), 2),\n"
        "    }\n"
        "```"
    )
    assert bt.evaluate_turn_detail(tasks["refactor_latency_summary"], refactor_ok, [])["task_passed"] is True


def test_weakened_config_profiles_mutate_deterministically() -> None:
    base_tool = {"model": "qwen4", "messages": [{"role": "user", "content": "x" * 3000}], "max_tokens": 160, "tools": bt.EDIT_CONFIG_TOOL, "tool_choice": "auto"}
    p_notools, m_notools = bt.apply_weakened_config(base_tool, {}, "no_tools")
    assert "tools" not in p_notools and "tool_choice" not in p_notools
    assert "tools_stripped" in m_notools["applied"]

    p_trunc, _ = bt.apply_weakened_config(base_tool, {}, "truncated_ctx")
    assert len(p_trunc["messages"][0]["content"]) == 1000

    p_noisy, _ = bt.apply_weakened_config(base_tool, {}, "noisy_sampling")
    assert p_noisy["temperature"] == 1.8 and p_noisy["top_k"] == 200 and p_noisy["seed"] == 42


# ---------------------------------------------------------------------------
# P14: Compaction preserving system prompt + pinned facts & cache/reprefill split
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["sliding_summary", "drop_oldest"])
def test_compaction_preserves_system_prompt_and_pinned_facts(strategy: str) -> None:
    sys_p, pinned, steps = bt.build_long_session_plan(54, session_max_tokens=28672)
    mgr = bt.SessionContextManager(
        system_prompt=sys_p,
        pinned_facts=pinned,
        compact_at_tokens=6000,
        compact_strategy=strategy,
        keep_recent_messages=6,
    )
    for s in steps:
        msgs, _ = mgr.maybe_compact(s["user_msg"], turn_idx=s["turn_idx"])
        assert msgs[0]["role"] == "system"
        assert sys_p[:40] in msgs[0]["content"]
        for fact in pinned:
            assert fact in msgs[0]["content"]
        mgr.commit_turn(s["user_msg"], s["deterministic_reply"])

    assert len(mgr.compaction_events) >= 3
    if strategy == "sliding_summary":
        assert len(mgr.summary_lines) > 24
        final_sys = mgr.build_messages({"role": "user", "content": "final"})[0]["content"]
        assert "PIN_EARLY_TOKEN=NOVA-7319" in final_sys
        assert "PIN_MID_TOKEN=QUASAR-4821" in final_sys


def test_harness_summary_truncation_and_cached_vs_reprefill_ttft() -> None:
    turns = [
        {"category": "session_patch", "ttft_ms": 12000.0, "cache_class": "reprefill", "finish_reason": "stop", "truncated": False, "attempt1_truncated": False, "retry_count": 0, "retry_recovered": False, "retry_task_recovered": False, "tool_parsed": None, "json_parsed": None, "code_passed": None, "task_passed": True, "reasoning_chars": 0, "content_chars": 6, "reported_prompt_tokens": 5000},
        {"category": "session_patch", "ttft_ms": 400.0, "cache_class": "cached", "finish_reason": "stop", "truncated": False, "attempt1_truncated": True, "retry_count": 1, "retry_recovered": True, "retry_task_recovered": True, "tool_parsed": None, "json_parsed": None, "code_passed": None, "task_passed": True, "reasoning_chars": 40, "content_chars": 6, "reported_prompt_tokens": 5500},
        {"category": "short_json", "ttft_ms": 350.0, "cache_class": "cached", "finish_reason": "length", "truncated": True, "attempt1_truncated": True, "retry_count": 1, "retry_recovered": False, "retry_task_recovered": False, "tool_parsed": None, "json_parsed": False, "code_passed": None, "task_passed": False, "reasoning_chars": 80, "content_chars": 0, "reported_prompt_tokens": 5600},
        {"category": "hard_tool", "ttft_ms": 15000.0, "cache_class": "reprefill", "finish_reason": "tool_calls", "truncated": False, "attempt1_truncated": False, "retry_count": 0, "retry_recovered": False, "retry_task_recovered": False, "tool_parsed": True, "json_parsed": None, "code_passed": None, "task_passed": True, "reasoning_chars": 0, "content_chars": 0, "reported_prompt_tokens": 6000},
    ]
    sm = br.summarize_harness_turns(turns, compaction_events=[{"turn_idx": 4}], weakened_config="none")
    assert sm["attempt1_truncated_count"] == 2
    assert sm["attempt1_truncated_pct"] == 50.0
    assert sm["truncated_count"] == 1
    assert sm["truncated_pct"] == 25.0
    assert sm["retry_count_total"] == 2
    assert sm["retry_recovered"] == 1
    assert sm["retry_task_recovered"] == 1
    # P4 clean split: 1/1 tool call, 0/1 JSON
    assert sm["tool_parsed"] == 1 and sm["tool_total"] == 1 and sm["tool_parsed_pct"] == 100.0
    assert sm["json_parsed"] == 0 and sm["json_total"] == 1 and sm["json_parsed_pct"] == 0.0
    # P14 cached vs reprefill separation
    assert sm["cached_count"] == 2 and sm["reprefill_count"] == 2
    assert sm["cached_turns_ttft"]["p50"] == 350.0
    assert sm["reprefill_turns_ttft"]["p50"] == 12000.0
    assert sm["compaction_count"] == 1


def test_classify_cache_event() -> None:
    assert bt.classify_cache_event(cache_n=0, prompt_n=4000, is_first_turn=True, compacted_this_turn=False) == "reprefill"
    assert bt.classify_cache_event(cache_n=4000, prompt_n=200, is_first_turn=False, compacted_this_turn=False) == "cached"
    assert bt.classify_cache_event(cache_n=4000, prompt_n=200, is_first_turn=False, compacted_this_turn=True) == "reprefill"
    assert bt.classify_cache_event(cache_n=100, prompt_n=4000, is_first_turn=False, compacted_this_turn=False) == "reprefill"


# ---------------------------------------------------------------------------
# P17: Kaggle Q8_0+ baseline schema & exact parity with local run_eval_suite.py
# ---------------------------------------------------------------------------

def test_kaggle_prompts_match_local_eval_suite() -> None:
    eval_src = (Path(__file__).resolve().parent.parent / "run_eval_suite.py").read_text(encoding="utf-8")
    assert len(kg.EVAL_PROMPTS) == 5
    for item in kg.EVAL_PROMPTS:
        assert item["id"] in eval_src, f"Missing eval id {item['id']} in run_eval_suite.py"
        # Check exact prompt text (normalize line breaks only)
        first_line = item["prompt"].splitlines()[0]
        assert first_line in eval_src, f"Prompt mismatch for {item['id']}: {first_line!r}"
        if item["type"] == "tool":
            props = item["tools"][0]["function"]["parameters"]["properties"]
            assert len(props) >= 1
            for prop in props:
                assert f'"{prop}"' in eval_src
        if item["type"] == "code":
            for assertion in item["tests"].strip().splitlines():
                assert assertion in eval_src, f"Missing assertion in run_eval_suite.py: {assertion}"


def test_kaggle_baseline_json_schema_and_metrics_core_integration(tmp_path: Path) -> None:
    base_file = tmp_path / "baseline_q8_0.json"
    eval_jsonl = tmp_path / "eval_runs.jsonl"
    baselines_json = tmp_path / "baselines.json"

    rec = {
        "timestamp": "2026-12-23T00:00:00+00:00",
        "eval_set": kg.EVAL_SET_ID,
        "eval_set_sha256": kg.eval_set_sha256(),
        "model": "qwen4-35b-a3b",
        "baseline_quant": "Q8_0",
        "quant": None,
        "n": 5,
        "baseline_passed": 5,
        "baseline_score": 1.0,
        "quant_score": None,
        "details": [{"id": eid, "passed": True} for eid in kg.EXPECTED_EVAL_IDS],
        "environment": "kaggle-dual-t4",
    }
    assert kg.validate_baseline_record(rec) == []
    base_file.write_text(json.dumps(rec), encoding="utf-8")

    local_entry = {
        "timestamp": "2026-12-23T01:00:00+00:00",
        "engine": "llama_cpp",
        "quant": "AD-IQ4_XS",
        "kv": "q8_0",
        "ctx": 32768,
        "evals": [
            {"id": eid, "passed": (i < 4)} for i, eid in enumerate(kg.EXPECTED_EVAL_IDS)
        ],
    }
    eval_jsonl.write_text(json.dumps(local_entry) + "\n", encoding="utf-8")

    merged = kg.merge_baseline_with_local_eval(
        baseline_path=base_file,
        local_eval_path=eval_jsonl,
        quant="AD-IQ4_XS",
        baselines_out=baselines_json,
    )
    assert kg.validate_baseline_record(merged, require_quant_pair=True) == []
    loss = read_baseline_quant_loss(baselines_json, active_model="qwen4-35b-a3b", active_quant="AD-IQ4_XS")
    assert loss["tag"] == "measured"
    assert loss["baseline_quant"] == "Q8_0"
    assert loss["n"] == 5
    assert loss["value"] == pytest.approx(-20.0)


def test_kaggle_grade_item_checks_all_types() -> None:
    by_id = {it["id"]: it for it in kg.EVAL_PROMPTS}
    ok_wf, _ = kg.grade_item(by_id["tool_write_file"], {"tool_calls": [{"function": {"name": "write_file", "arguments": '{"path":"hello.py","content":"print(\'ok\')"}'}}]})
    assert ok_wf is True
    bad_wf, _ = kg.grade_item(by_id["tool_write_file"], {"tool_calls": [{"function": {"name": "write_file", "arguments": '{"path":"hello.py","content":"pass"}'}}]})
    assert bad_wf is False

    ok_json, _ = kg.grade_item(by_id["json_schema_strict"], {"content": '{"gpu":"NVIDIA GeForce RTX 3050 6GB Laptop GPU","vram_mb":6144,"compute_cap":"8.6"}'})
    assert ok_json is True
    bad_json, _ = kg.grade_item(by_id["json_schema_strict"], {"content": '{"gpu":"Other","vram_mb":6144,"compute_cap":"8.6"}'})
    assert bad_json is False


def test_end_to_end_cli_dry_run_long_session(capsys: pytest.CaptureFixture[str]) -> None:
    args = br.build_arg_parser().parse_args([
        "--label", "test-dry",
        "--suite", "long_session",
        "--turns", "54",
        "--compact-at-tokens", "12000",
        "--compact-strategy", "sliding_summary",
        "--dry-run",
    ])
    summary = br.run_benchmark(args)
    assert summary["turns"] == 54
    assert summary["compaction_count"] >= 1
    assert summary["peak_approx_prompt_tokens"] <= 14000
    assert json.loads(capsys.readouterr().out)["suite"] == "long_session"
