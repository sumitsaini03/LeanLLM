"""Unit tests for P0 correctness & P1 run/compare invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from server import metrics_core as mc


def test_goodput_never_exceeds_output_throughput_and_ignores_prompt_tokens() -> None:
    turns = [
        {"completion_tokens": 100, "prompt_tokens": 5000, "ttft_ms": 1000.0, "tpot_ms": 50.0, "busy_ms": 10000.0, "decode_tps": 200.0},
        {"completion_tokens": 100, "prompt_tokens": 4000, "ttft_ms": 25000.0, "tpot_ms": 120.0, "busy_ms": 10000.0, "decode_tps": 5.0},
    ]
    res = mc.compute_goodput_and_output_tps(turns, slo_ttft_ms=20000.0, slo_itl_ms=100.0)
    # Only turn 1 passes SLO -> 100 output tokens / 20s busy time = 5.0 tok/s
    # Total output tokens = 200 / 20s = 10.0 tok/s (prompt tokens MUST be excluded)
    assert res["output_tps"] == 10.0
    assert res["goodput_tps"] == 5.0
    assert res["goodput_tps"] <= res["output_tps"]
    assert res["slo_pass"] == 1
    assert res["slo_total"] == 2
    assert res["slo_pct"] == 50.0


def test_goodput_with_wall_clock_window() -> None:
    turns = [
        {"completion_tokens": 50, "ttft_ms": 500.0, "tpot_ms": 40.0, "busy_ms": 2500.0},
    ]
    res = mc.compute_goodput_and_output_tps(turns, slo_ttft_ms=20000.0, slo_itl_ms=100.0, window_s=10.0)
    assert res["goodput_tps"] == 5.0
    assert res["output_tps"] == 5.0


def test_goodput_never_averages_fast_and_slow_turn_rates() -> None:
    # Old buggy code averaged per-turn decode_tps: (166.0 + 8.0) / 2 = 87.0 tok/s!
    turns = [
        {"completion_tokens": 20, "ttft_ms": 50.0, "tpot_ms": 6.0, "busy_ms": 200.0, "decode_tps": 166.0},
        {"completion_tokens": 200, "ttft_ms": 1000.0, "tpot_ms": 80.0, "busy_ms": 25000.0, "decode_tps": 8.0},
    ]
    res = mc.compute_goodput_and_output_tps(turns, slo_ttft_ms=20000.0, slo_itl_ms=100.0)
    assert res["output_tps"] == round(220 / 25.2, 2)
    assert res["goodput_tps"] == res["output_tps"]
    assert res["goodput_tps"] < 10.0


def test_percentile_bundle_low_confidence_flag() -> None:
    small = [float(i) for i in range(1, 31)]
    b_small = mc.percentile_bundle(small)
    assert b_small["n"] == 30
    assert b_small["low_confidence_p99"] is True
    assert b_small["p50"] == 15.0
    assert b_small["p95"] == 29.0
    assert b_small["p99"] == 30.0

    large = [float(i) for i in range(1, 101)]
    b_large = mc.percentile_bundle(large)
    assert b_large["n"] == 100
    assert b_large["low_confidence_p99"] is False
    assert b_large["p50"] == 50.0
    assert b_large["p95"] == 95.0
    assert b_large["p99"] == 99.0


def test_integrate_energy_trapezoid_and_tokens_per_joule() -> None:
    # 0s: 20W, 2s: 40W, 4s: 40W -> (0.5*(20+40)*2) + (0.5*(40+40)*2) = 60 + 80 = 140 J
    j = mc.integrate_energy_joules([(0.0, 20.0), (2.0, 40.0), (4.0, 40.0)])
    assert j == 140.0
    assert mc.integrate_energy_joules([(1.0, 25.0)]) is None

    # Turn 2 has no energy sample, so it MUST NOT pollute tokens_per_joule numerator
    turns = [
        {"completion_tokens": 70, "ttft_ms": 500.0, "tpot_ms": 50.0, "busy_ms": 4000.0, "gpu_energy_j": 140.0},
        {"completion_tokens": 500, "ttft_ms": 500.0, "tpot_ms": 50.0, "busy_ms": 4000.0, "gpu_energy_j": None},
    ]
    s = mc.summarize_run_turns(turns)
    assert s["gpu_energy_j"] == 140.0
    assert s["energy_turns"] == 1
    assert s["tokens_per_joule"] == pytest.approx(70 / 140.0, abs=1e-4)


def test_read_baseline_quant_loss_requires_real_baseline(tmp_path: Path) -> None:
    missing = tmp_path / "baselines.json"
    res_na = mc.read_baseline_quant_loss(missing, "qwen4-35b-a3b", "AD-IQ4_XS")
    assert res_na["value"] is None
    assert res_na["tag"] == "na"

    missing.write_text(
        json.dumps([
            {
                "model": "qwen4-35b-a3b",
                "quant": "AD-IQ4_XS",
                "baseline_quant": "Q8_0",
                "n": 100,
                "baseline_score": 0.84,
                "quant_score": 0.81,
            }
        ]),
        encoding="utf-8",
    )
    res_ok = mc.read_baseline_quant_loss(missing, "qwen4-35b-a3b", "AD-IQ4_XS")
    assert res_ok["tag"] == "measured"
    assert res_ok["value"] == -3.0
    assert "vs Q8_0" in res_ok["sub"]
    assert "n=100" in res_ok["sub"]


def test_dense_hardware_constants() -> None:
    # RTX 3050 6 GB GA107 verified dense FP16 TC peak (NOT sparse 34.0!)
    assert mc.GPU_DENSE_FP16_TC_TFLOPS == pytest.approx(15.28, abs=0.05)
    assert mc.GPU_DENSE_FP32_TFLOPS == pytest.approx(7.64, abs=0.05)
    assert mc.GPU_PEAK_MEM_BW_GBS == pytest.approx(168.02, abs=0.1)
    assert mc.SYS_RAM_PEAK_BW_GBS == pytest.approx(76.8, abs=0.1)
    assert mc.GPU_RIDGE_POINT_FLOP_B == pytest.approx(90.9, abs=0.5)


def test_save_load_and_compare_runs(tmp_path: Path) -> None:
    ra = {
        "run_id": "20261222T010000Z-base",
        "label": "baseline",
        "fingerprint": {"engine": "llama_cpp", "model": "qwen4-35b-a3b", "flags": {"ub": 512}},
        "turns": [{"completion_tokens": 100, "prompt_n": 1000, "cache_n": 0, "ttft_ms": 20000.0, "tpot_ms": 60.0, "busy_ms": 26000.0, "gen_ms": 6000.0, "gpu_energy_j": 500.0, "vram_used_mb": 4100, "task_passed": True}],
    }
    rb = {
        "run_id": "20261222T020000Z-ub1024",
        "label": "ub-1024",
        "fingerprint": {"engine": "llama_cpp", "model": "qwen4-35b-a3b", "flags": {"ub": 1024}},
        "turns": [{"completion_tokens": 100, "prompt_n": 500, "cache_n": 500, "ttft_ms": 10000.0, "tpot_ms": 60.0, "busy_ms": 16000.0, "gen_ms": 6000.0, "gpu_energy_j": 350.0, "vram_used_mb": 4400, "task_passed": True}],
    }
    ra["summary"] = mc.summarize_run_turns(ra["turns"])
    rb["summary"] = mc.summarize_run_turns(rb["turns"])
    mc.save_run_record(tmp_path, ra)
    mc.save_run_record(tmp_path, rb)
    assert mc.load_run_record(tmp_path, ra["run_id"]) is not None
    assert mc.load_run_record(tmp_path, "../escape") is None

    cmp = mc.compare_run_summaries(ra, rb)
    by_label = {m["label"]: m for m in cmp["metrics"]}
    assert by_label["TTFT P95"]["pct_change"] == -50.0
    assert by_label["TTFT P95"]["improved"] is True
    assert by_label["GPU energy"]["pct_change"] == -30.0
    assert by_label["GPU energy"]["improved"] is True
    assert rb["summary"]["prefix_cache_hit_pct"] == 50.0
