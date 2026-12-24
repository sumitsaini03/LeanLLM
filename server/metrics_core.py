"""Core verified KPI math, run fingerprints, and P0/P1 helpers for LeanLLM-6GB.

Hardware constants verified directly on this laptop via nvcuda.dll + pynvml + Win32 CIM:
  - GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU (GA107, sm_86)
  - SMs: 20  |  CUDA cores: 2,560  |  Tensor Cores (3rd gen): 80
  - CUDA reported clock: 1,492 MHz (NVML max clock bin: 2,100 MHz)
  - Dense FP16 Tensor rate: 20 SMs * 512 FLOP/clk/SM * 1.492 GHz = 15.278 TFLOPS (NOT 2:4 sparse ~30.6+)
  - GDDR6 peak BW: 96-bit * 2 * 7,001 MHz / 8 = 168.02 GB/s
  - System RAM: 2 x 12 GB DDR5-4800 (dual-channel peak = 76.8 GB/s)
  - CPU: AMD Ryzen 5 7235HS (4 cores, 8 logical processors)
  - PCIe Gen4 x8 measured host->device probe (strata.exe): 13.4 GB/s
"""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Verified hardware constants (laptop GA107 RTX 3050 6 GB)
GPU_SM_COUNT = 20
GPU_CUDA_CORES = 2560
GPU_CUDA_CLOCK_MHZ = 1492.0
GPU_DENSE_FP16_TC_TFLOPS = round((GPU_SM_COUNT * 512 * GPU_CUDA_CLOCK_MHZ) / 1_000_000.0, 2)  # 15.28 TFLOPS dense
GPU_DENSE_FP32_TFLOPS = round((GPU_SM_COUNT * 128 * 2 * GPU_CUDA_CLOCK_MHZ) / 1_000_000.0, 2)  # 7.64 TFLOPS dense
GPU_PEAK_MEM_BW_GBS = round((96 * 2 * 7001) / 8000.0, 2)  # 168.02 GB/s
SYS_RAM_PEAK_BW_GBS = round((2 * 64 * 4800) / 8000.0, 2)  # 76.8 GB/s dual-channel DDR5-4800
PCIE_MEASURED_PROBE_GBS = 13.4
GPU_RIDGE_POINT_FLOP_B = round((GPU_DENSE_FP16_TC_TFLOPS * 1000.0) / GPU_PEAK_MEM_BW_GBS, 1)  # 90.9 FLOP/B

DEFAULT_COST_PER_KWH_USD = 0.10
SLO_PROFILES: dict[str, dict[str, float | str]] = {
    "35b_moe": {"label": "35B MoE", "ttft_ms": 20000.0, "itl_ms": 100.0},
    "interactive": {"label": "Interactive", "ttft_ms": 2500.0, "itl_ms": 50.0},
}

_runs_lock = threading.Lock()


def nearest_rank_percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile for pct in (0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil((pct / 100.0) * len(ordered))))
    return ordered[rank - 1]


def percentile_bundle(values: list[float], digits: int = 1) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"p50": None, "p95": None, "p99": None, "n": 0, "low_confidence_p99": True}
    return {
        "p50": round(float(nearest_rank_percentile(values, 50.0) or 0.0), digits),
        "p95": round(float(nearest_rank_percentile(values, 95.0) or 0.0), digits),
        "p99": round(float(nearest_rank_percentile(values, 99.0) or 0.0), digits),
        "n": n,
        "low_confidence_p99": n < 100,
    }


def integrate_energy_joules(samples: list[tuple[float, float]]) -> float | None:
    """Trapezoidal integration of (timestamp_s, power_w) samples to joules."""
    if len(samples) < 2:
        return None
    ordered = sorted(samples, key=lambda pair: pair[0])
    total_j = 0.0
    for (t0, p0), (t1, p1) in zip(ordered, ordered[1:]):
        dt = t1 - t0
        if dt > 0 and p0 >= 0 and p1 >= 0:
            total_j += 0.5 * (p0 + p1) * dt
    return round(total_j, 4)


def compute_goodput_and_output_tps(
    turns: list[dict[str, Any]],
    *,
    slo_ttft_ms: float,
    slo_itl_ms: float,
    window_s: float | None = None,
) -> dict[str, Any]:
    """Compute true goodput: SLO-passing output tokens / busy serving time of ALL turns.

    Never averages per-turn rates and never counts prompt tokens.
    Guarantees goodput_tps <= output_tps for the exact same turns.
    Tracks exact per-turn and aggregate SLO failure breakdown.
    """
    valid: list[tuple[int, dict[str, Any]]] = []
    slo_fail_missing = 0
    turn_failures: list[dict[str, Any]] = []
    itl_metric_counts = {"itl_p95_ms": 0, "tpot_ms": 0}

    for idx, t in enumerate(turns):
        has_out = t.get("completion_tokens") is not None and float(t["completion_tokens"]) >= 0
        has_ttft = t.get("ttft_ms") is not None
        has_itl = t.get("tpot_ms") is not None or t.get("itl_p95_ms") is not None
        has_busy = t.get("busy_ms") is not None and float(t["busy_ms"]) > 0
        if has_out and has_ttft and has_itl and has_busy:
            valid.append((idx, t))
        else:
            slo_fail_missing += 1
            missing_fields: list[str] = []
            if not has_out:
                missing_fields.append("completion_tokens")
            if not has_ttft:
                missing_fields.append("ttft_ms")
            if not has_itl:
                missing_fields.append("itl_ms")
            if not has_busy:
                missing_fields.append("busy_ms")
            turn_failures.append({
                "index": idx,
                "turn_id": t.get("turn_id"),
                "task_name": t.get("task_name"),
                "failed_conditions": ["missing_metrics"],
                "missing_fields": missing_fields,
                "ttft_ms": t.get("ttft_ms"),
                "itl_ms": t.get("itl_p95_ms") if t.get("itl_p95_ms") is not None else t.get("tpot_ms"),
                "tpot_ms": t.get("tpot_ms"),
                "itl_metric": None,
            })

    empty_breakdown = {
        "pass": 0,
        "fail_ttft": 0,
        "fail_itl": 0,
        "fail_both": 0,
        "fail_missing": slo_fail_missing,
        "itl_p95_fail_tpot_pass": 0,
        "tool_call_buffered_gap_count": 0,
        "total_turns": len(turns),
        "slo_total": len(valid),
        "slo_ttft_ms": slo_ttft_ms,
        "slo_itl_ms": slo_itl_ms,
        "itl_metric_counts": itl_metric_counts,
        "turn_failures": turn_failures,
        "homogeneous": True,
        "distinct_configs": [],
    }
    distinct_sigs = sorted({
        (str(t.get("engine") or ""), str(t.get("model") or ""), str(t.get("quant") or ""), str(t.get("kv") or ""))
        for t in turns
        if t.get("model")
    })
    homogeneous = len(distinct_sigs) <= 1
    empty_breakdown["homogeneous"] = homogeneous
    empty_breakdown["distinct_configs"] = [list(s) for s in distinct_sigs]
    if not valid:
        return {
            "goodput_tps": None,
            "output_tps": None,
            "slo_pct": None,
            "slo_pass": 0,
            "slo_total": 0,
            "slo_fail_ttft": 0,
            "slo_fail_itl": 0,
            "slo_fail_both": 0,
            "slo_fail_missing": slo_fail_missing,
            "slo_output_tokens": 0,
            "total_output_tokens": 0,
            "busy_s": 0.0,
            "slo_breakdown": empty_breakdown,
        }

    total_busy_s = (
        window_s
        if (window_s is not None and window_s > 0)
        else sum(float(t["busy_ms"]) for _, t in valid) / 1000.0
    )
    if total_busy_s <= 0:
        return {
            "goodput_tps": None,
            "output_tps": None,
            "slo_pct": None,
            "slo_pass": 0,
            "slo_total": len(valid),
            "slo_fail_ttft": 0,
            "slo_fail_itl": 0,
            "slo_fail_both": 0,
            "slo_fail_missing": slo_fail_missing,
            "slo_output_tokens": 0,
            "total_output_tokens": 0,
            "busy_s": 0.0,
            "slo_breakdown": empty_breakdown,
        }

    total_out = 0
    slo_out = 0
    slo_pass = 0
    slo_fail_ttft = 0
    slo_fail_itl = 0
    slo_fail_both = 0
    itl_p95_fail_tpot_pass = 0
    tool_call_buffered_gap_count = 0
    for idx, t in valid:
        out_tok = int(t["completion_tokens"])
        total_out += out_tok
        if t.get("itl_p95_ms") is not None:
            itl_val = float(t["itl_p95_ms"])
            itl_metric = "itl_p95_ms"
        else:
            itl_val = float(t["tpot_ms"])
            itl_metric = "tpot_ms"
        itl_metric_counts[itl_metric] += 1
        ttft_val = float(t["ttft_ms"])
        failed_ttft = ttft_val > slo_ttft_ms
        failed_itl = itl_val > slo_itl_ms
        tpot_pass_itl_fail = (
            failed_itl
            and itl_metric == "itl_p95_ms"
            and t.get("tpot_ms") is not None
            and float(t["tpot_ms"]) <= slo_itl_ms
        )
        tc_buffered_gap = bool(tpot_pass_itl_fail and (t.get("tool_calls") or 0) > 0)
        if tpot_pass_itl_fail:
            itl_p95_fail_tpot_pass += 1
        if tc_buffered_gap:
            tool_call_buffered_gap_count += 1
        if failed_ttft and failed_itl:
            slo_fail_both += 1
            conds = ["ttft", "itl"]
            if tc_buffered_gap:
                conds.append("tool_call_buffered_gap")
            turn_failures.append({
                "index": idx,
                "turn_id": t.get("turn_id"),
                "task_name": t.get("task_name"),
                "failed_conditions": conds,
                "ttft_ms": ttft_val,
                "itl_ms": itl_val,
                "tpot_ms": t.get("tpot_ms"),
                "itl_metric": itl_metric,
                "tpot_pass_itl_p95_fail": tpot_pass_itl_fail,
                "tool_call_buffered_gap": tc_buffered_gap,
            })
        elif failed_ttft:
            slo_fail_ttft += 1
            turn_failures.append({
                "index": idx,
                "turn_id": t.get("turn_id"),
                "task_name": t.get("task_name"),
                "failed_conditions": ["ttft"],
                "ttft_ms": ttft_val,
                "itl_ms": itl_val,
                "tpot_ms": t.get("tpot_ms"),
                "itl_metric": itl_metric,
                "tpot_pass_itl_p95_fail": False,
                "tool_call_buffered_gap": False,
            })
        elif failed_itl:
            slo_fail_itl += 1
            conds = ["itl"]
            if tc_buffered_gap:
                conds.append("tool_call_buffered_gap")
            turn_failures.append({
                "index": idx,
                "turn_id": t.get("turn_id"),
                "task_name": t.get("task_name"),
                "failed_conditions": conds,
                "ttft_ms": ttft_val,
                "itl_ms": itl_val,
                "tpot_ms": t.get("tpot_ms"),
                "itl_metric": itl_metric,
                "tpot_pass_itl_p95_fail": tpot_pass_itl_fail,
                "tool_call_buffered_gap": tc_buffered_gap,
            })
        else:
            slo_pass += 1
            slo_out += out_tok

    output_tps = round(total_out / total_busy_s, 2)
    goodput_tps = round(slo_out / total_busy_s, 2)
    # Hard invariant guard against float rounding drift
    if goodput_tps > output_tps:
        goodput_tps = output_tps
    breakdown = {
        "pass": slo_pass,
        "fail_ttft": slo_fail_ttft,
        "fail_itl": slo_fail_itl,
        "fail_both": slo_fail_both,
        "fail_missing": slo_fail_missing,
        "itl_p95_fail_tpot_pass": itl_p95_fail_tpot_pass,
        "tool_call_buffered_gap_count": tool_call_buffered_gap_count,
        "total_turns": len(turns),
        "slo_total": len(valid),
        "slo_ttft_ms": slo_ttft_ms,
        "slo_itl_ms": slo_itl_ms,
        "itl_metric_counts": itl_metric_counts,
        "turn_failures": turn_failures,
        "homogeneous": homogeneous,
        "distinct_configs": [list(s) for s in distinct_sigs],
    }
    return {
        "goodput_tps": goodput_tps,
        "output_tps": output_tps,
        "slo_pct": round((slo_pass / len(valid)) * 100.0, 1),
        "slo_pass": slo_pass,
        "slo_total": len(valid),
        "slo_fail_ttft": slo_fail_ttft,
        "slo_fail_itl": slo_fail_itl,
        "slo_fail_both": slo_fail_both,
        "slo_fail_missing": slo_fail_missing,
        "slo_output_tokens": slo_out,
        "total_output_tokens": total_out,
        "busy_s": round(total_busy_s, 3),
        "slo_breakdown": breakdown,
    }


def make_run_id(engine: str, label: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in (label or engine)).strip("-")[:32]
    return f"{stamp}-{slug or 'run'}"


def save_run_record(runs_dir: Path, record: dict[str, Any]) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{record['run_id']}.json"
    with _runs_lock:
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def load_run_record(runs_dir: Path, run_id: str) -> dict[str, Any] | None:
    safe_id = Path(run_id).name
    path = (runs_dir / f"{safe_id}.json").resolve()
    if path.parent != runs_dir.resolve() or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_run_records(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*.json"), reverse=True):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            items.append(rec)
        except Exception:
            continue
    return items


def summarize_run_turns(
    turns: list[dict[str, Any]],
    *,
    slo_profile: str = "35b_moe",
    cost_per_kwh: float = DEFAULT_COST_PER_KWH_USD,
    wall_window_s: float | None = None,
) -> dict[str, Any]:
    prof = SLO_PROFILES.get(slo_profile, SLO_PROFILES["35b_moe"])
    ttfts = [float(t["ttft_ms"]) for t in turns if t.get("ttft_ms") is not None]
    # Prefer true per-chunk ITL samples when recorded; else fall back to per-turn mean TPOT explicitly labeled.
    raw_itl_samples: list[float] = []
    for t in turns:
        samples = t.get("itl_samples_ms")
        if isinstance(samples, list):
            raw_itl_samples.extend(float(x) for x in samples if x is not None and float(x) >= 0)
    itl_source = "per-token chunk" if raw_itl_samples else "per-turn mean TPOT"
    itl_vals = raw_itl_samples if raw_itl_samples else [float(t["tpot_ms"]) for t in turns if t.get("tpot_ms") is not None]

    prefills = [float(t["prefill_tps"]) for t in turns if t.get("prefill_tps") is not None and float(t["prefill_tps"]) > 0]
    decodes = [float(t["decode_tps"]) for t in turns if t.get("decode_tps") is not None and float(t["decode_tps"]) > 0]
    vrams = [float(t["vram_used_mb"]) for t in turns if t.get("vram_used_mb") is not None]
    rams = [float(t["ram_used_gb"]) for t in turns if t.get("ram_used_gb") is not None]

    # GPU energy strictly over turns that actually have BOTH integrated gpu_energy_j and completion_tokens
    energy_turns = [
        t for t in turns
        if t.get("gpu_energy_j") is not None and float(t["gpu_energy_j"]) > 0
        and t.get("completion_tokens") is not None and int(t["completion_tokens"]) > 0
    ]
    total_energy_j = sum(float(t["gpu_energy_j"]) for t in energy_turns) if energy_turns else None
    energy_out_tok = sum(int(t["completion_tokens"]) for t in energy_turns) if energy_turns else 0
    tok_per_j = round(energy_out_tok / total_energy_j, 4) if (total_energy_j and total_energy_j > 0) else None
    cost_1m = (
        round(((total_energy_j / 3_600_000.0) * (1_000_000.0 / energy_out_tok)) * cost_per_kwh, 4)
        if (total_energy_j and energy_out_tok > 0)
        else None
    )

    # CPU package energy (Windows EMI RAPL) strictly over turns with cpu_energy_j and completion_tokens
    cpu_energy_turns = [
        t for t in turns
        if t.get("cpu_energy_j") is not None and float(t["cpu_energy_j"]) > 0
        and t.get("completion_tokens") is not None and int(t["completion_tokens"]) > 0
    ]
    total_cpu_energy_j = sum(float(t["cpu_energy_j"]) for t in cpu_energy_turns) if cpu_energy_turns else None
    cpu_energy_out_tok = sum(int(t["completion_tokens"]) for t in cpu_energy_turns) if cpu_energy_turns else 0
    cpu_tok_per_j = (
        round(cpu_energy_out_tok / total_cpu_energy_j, 4)
        if (total_cpu_energy_j and total_cpu_energy_j > 0)
        else None
    )

    # Combined GPU + CPU package energy strictly over turns having BOTH counters and completion_tokens
    combined_turns = [
        t for t in turns
        if t.get("gpu_energy_j") is not None and float(t["gpu_energy_j"]) > 0
        and t.get("cpu_energy_j") is not None and float(t["cpu_energy_j"]) > 0
        and t.get("completion_tokens") is not None and int(t["completion_tokens"]) > 0
    ]
    combined_energy_j = (
        sum(float(t["gpu_energy_j"]) + float(t["cpu_energy_j"]) for t in combined_turns)
        if combined_turns
        else None
    )
    combined_out_tok = sum(int(t["completion_tokens"]) for t in combined_turns) if combined_turns else 0
    combined_tok_per_j = (
        round(combined_out_tok / combined_energy_j, 4)
        if (combined_energy_j and combined_energy_j > 0)
        else None
    )
    combined_cost_1m = (
        round(((combined_energy_j / 3_600_000.0) * (1_000_000.0 / combined_out_tok)) * cost_per_kwh, 4)
        if (combined_energy_j and combined_out_tok > 0)
        else None
    )

    # Prefix cache hit rate: sum(cache_n) / sum(cache_n + prompt_n_eval)
    cache_sum = sum(int(t["cache_n"]) for t in turns if t.get("cache_n") is not None)
    prompt_eval_sum = sum(int(t["prompt_n"]) for t in turns if t.get("prompt_n") is not None)
    has_cache_data = any(t.get("cache_n") is not None and t.get("prompt_n") is not None for t in turns)
    prefix_hit_pct = (
        round((cache_sum / (cache_sum + prompt_eval_sum)) * 100.0, 1)
        if (has_cache_data and (cache_sum + prompt_eval_sum) > 0)
        else None
    )

    # Speculative decoding acceptance
    draft_sum = sum(int(t["draft_n"]) for t in turns if t.get("draft_n") is not None)
    draft_acc = sum(int(t["draft_n_accepted"]) for t in turns if t.get("draft_n_accepted") is not None)
    spec_pct = round((draft_acc / draft_sum) * 100.0, 1) if draft_sum > 0 else None

    # Task success rate
    task_graded = [t for t in turns if t.get("task_passed") is not None]
    task_passed = sum(1 for t in task_graded if t.get("task_passed") is True)
    tool_graded = [t for t in turns if t.get("tool_parsed") is not None]
    tool_parsed = sum(1 for t in tool_graded if t.get("tool_parsed") is True)

    # Finish reason / thinking truncation summary (backward-compatible when absent)
    finish_reason_counts: dict[str, int] = {}
    truncated_total = 0
    truncated_count = 0
    for t in turns:
        fr = t.get("finish_reason")
        if fr is not None and str(fr) != "":
            fr_key = str(fr)
            finish_reason_counts[fr_key] = finish_reason_counts.get(fr_key, 0) + 1
        has_trunc_info = (t.get("truncated") is not None) or (fr is not None and str(fr) != "")
        if has_trunc_info:
            truncated_total += 1
            if t.get("truncated") is True or fr == "length":
                truncated_count += 1
    truncated_pct = round((truncated_count / truncated_total) * 100.0, 1) if truncated_total > 0 else None

    r_chars_vals = [int(t["reasoning_chars"]) for t in turns if t.get("reasoning_chars") is not None]
    c_chars_vals = [int(t["content_chars"]) for t in turns if t.get("content_chars") is not None]
    r_tok_vals = [int(t["reasoning_tokens"]) for t in turns if t.get("reasoning_tokens") is not None]
    c_tok_vals = [int(t["content_tokens"]) for t in turns if t.get("content_tokens") is not None]

    gp = compute_goodput_and_output_tps(
        turns,
        slo_ttft_ms=float(prof["ttft_ms"]),
        slo_itl_ms=float(prof["itl_ms"]),
        window_s=wall_window_s,
    )

    # Total token throughput weighted by decode time (NOT naive mean of rates)
    dec_out = sum(int(t["completion_tokens"]) for t in turns if t.get("completion_tokens") and t.get("gen_ms") and float(t["gen_ms"]) > 0)
    dec_s = sum(float(t["gen_ms"]) / 1000.0 for t in turns if t.get("completion_tokens") and t.get("gen_ms") and float(t["gen_ms"]) > 0)
    weighted_decode_tps = round(dec_out / dec_s, 2) if dec_s > 0 else (round(sum(decodes) / len(decodes), 2) if decodes else None)

    pre_tok = sum(int(t["prompt_n"]) for t in turns if t.get("prompt_n") and t.get("ttft_ms") and float(t["ttft_ms"]) > 0)
    pre_s = sum(float(t["ttft_ms"]) / 1000.0 for t in turns if t.get("prompt_n") and t.get("ttft_ms") and float(t["ttft_ms"]) > 0)
    weighted_prefill_tps = round(pre_tok / pre_s, 2) if pre_s > 0 else (round(sum(prefills) / len(prefills), 2) if prefills else None)

    # Check config homogeneity when turns explicitly carry engine/model/quant/kv metadata
    distinct_sigs = sorted({
        (str(t.get("engine") or ""), str(t.get("model") or ""), str(t.get("quant") or ""), str(t.get("kv") or ""))
        for t in turns
        if t.get("model")
    })
    homogeneous = len(distinct_sigs) <= 1

    return {
        "n_turns": len(turns),
        "homogeneous": homogeneous,
        "distinct_configs": [list(s) for s in distinct_sigs],
        "ttft": percentile_bundle(ttfts, digits=1),
        "itl": {**percentile_bundle(itl_vals, digits=2), "source": itl_source, "turn_count": len(turns)},
        "goodput": gp,
        "slo_breakdown": gp["slo_breakdown"],
        "prefill_tps": weighted_prefill_tps,
        "decode_tps": weighted_decode_tps,
        "vram_peak_mb": round(max(vrams)) if vrams else None,
        "ram_peak_gb": round(max(rams), 2) if rams else None,
        "gpu_energy_j": round(total_energy_j, 2) if total_energy_j is not None else None,
        "energy_turns": len(energy_turns),
        "tokens_per_joule": tok_per_j,
        "cost_per_1m_usd": cost_1m,
        "cpu_energy_j": round(total_cpu_energy_j, 2) if total_cpu_energy_j is not None else None,
        "cpu_energy_turns": len(cpu_energy_turns),
        "cpu_tokens_per_joule": cpu_tok_per_j,
        "total_energy_j": round(combined_energy_j, 2) if combined_energy_j is not None else None,
        "total_energy_turns": len(combined_turns),
        "total_tokens_per_joule": combined_tok_per_j,
        "total_cost_per_1m_usd": combined_cost_1m,
        "prefix_cache_hit_pct": prefix_hit_pct,
        "cache_tokens": cache_sum if has_cache_data else None,
        "prompt_eval_tokens": prompt_eval_sum if has_cache_data else None,
        "spec_accept_pct": spec_pct,
        "task_success_pct": round((task_passed / len(task_graded)) * 100.0, 1) if task_graded else None,
        "task_passed": task_passed,
        "task_total": len(task_graded),
        "tool_parsed_pct": round((tool_parsed / len(tool_graded)) * 100.0, 1) if tool_graded else None,
        "tool_parsed": tool_parsed,
        "tool_total": len(tool_graded),
        "finish_reason_counts": finish_reason_counts,
        "truncated_count": truncated_count,
        "truncated_total": truncated_total,
        "truncated_pct": truncated_pct,
        "reasoning_chars_total": sum(r_chars_vals) if r_chars_vals else None,
        "content_chars_total": sum(c_chars_vals) if c_chars_vals else None,
        "reasoning_tokens_total": sum(r_tok_vals) if r_tok_vals else None,
        "content_tokens_total": sum(c_tok_vals) if c_tok_vals else None,
    }


FINGERPRINT_COMPARE_KEYS: tuple[str, ...] = (
    "engine",
    "model",
    "quant",
    "kv",
    "ctx",
    "ub",
    "cram",
    "ctxcp",
    "cms",
    "reasoning",
    "reasoning_budget",
    "reasoning_preserve",
    "reasoning_budget_message",
    "max_tokens",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
)


def _fp_value(fp: dict[str, Any], key: str) -> Any:
    if key in fp and fp[key] is not None:
        return fp[key]
    flags = fp.get("flags")
    if isinstance(flags, dict) and key in flags and flags[key] is not None:
        return flags[key]
    return None


def evaluate_all_turns_ttft_gate(
    turns: list[dict[str, Any]],
    *,
    threshold_ms: float = 20000.0,
) -> dict[str, Any]:
    """Gate TTFT P95 across ALL turns (including slow re-reads, never excluding cache misses)."""
    ttfts = [
        float(t["ttft_ms"])
        for t in turns
        if isinstance(t, dict) and t.get("ttft_ms") is not None
    ]
    if not ttfts:
        return {
            "passed": False,
            "all_turns_n": 0,
            "all_turns_ttft_p95_ms": None,
            "threshold_ms": threshold_ms,
            "slow_turns_over_threshold": 0,
            "reason": "no_turns_recorded",
        }
    bundle = percentile_bundle(ttfts)
    p95 = bundle["p95"]
    slow_n = sum(1 for v in ttfts if v > threshold_ms)
    passed = (p95 is not None) and (p95 <= threshold_ms)
    return {
        "passed": passed,
        "all_turns_n": len(ttfts),
        "all_turns_ttft_p50_ms": bundle["p50"],
        "all_turns_ttft_p95_ms": p95,
        "all_turns_ttft_p99_ms": bundle["p99"],
        "threshold_ms": threshold_ms,
        "slow_turns_over_threshold": slow_n,
        "reason": None if passed else f"all_turns_ttft_p95_ms ({p95}) > {threshold_ms}",
    }


def compare_run_summaries(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, Any]:
    """Compare run_a (before) vs run_b (after) with exact % change and full fingerprint mismatch check."""
    sa = run_a.get("summary") or {}
    sb = run_b.get("summary") or {}

    def entry(label: str, va: float | None, vb: float | None, unit: str, lower_is_better: bool) -> dict[str, Any]:
        pct = None
        if va is not None and vb is not None and va != 0:
            pct = round(((vb - va) / abs(va)) * 100.0, 1)
        improved = None
        if pct is not None and pct != 0:
            improved = (pct < 0) if lower_is_better else (pct > 0)
        return {
            "label": label,
            "before": va,
            "after": vb,
            "unit": unit,
            "pct_change": pct,
            "lower_is_better": lower_is_better,
            "improved": improved,
        }

    fp_a = run_a.get("fingerprint") or {}
    fp_b = run_b.get("fingerprint") or {}
    core_keys = ("engine", "model", "quant")
    mismatch_fields = [
        k for k in core_keys
        if _fp_value(fp_a, k) is not None and _fp_value(fp_b, k) is not None and _fp_value(fp_a, k) != _fp_value(fp_b, k)
    ]
    flag_mismatches = [
        k for k in FINGERPRINT_COMPARE_KEYS
        if k not in core_keys
        and _fp_value(fp_a, k) is not None
        and _fp_value(fp_b, k) is not None
        and _fp_value(fp_a, k) != _fp_value(fp_b, k)
    ]

    return {
        "before_id": run_a.get("run_id"),
        "after_id": run_b.get("run_id"),
        "before_label": run_a.get("label") or run_a.get("run_id"),
        "after_label": run_b.get("label") or run_b.get("run_id"),
        "before_fp": fp_a,
        "after_fp": fp_b,
        "mismatch_fields": mismatch_fields,
        "flag_mismatches": flag_mismatches,
        "all_mismatches": mismatch_fields + flag_mismatches,
        "cross_config_warning": bool(mismatch_fields),
        "config_mismatch_warning": bool(mismatch_fields or flag_mismatches),
        "metrics": [
            entry("TTFT P50", (sa.get("ttft") or {}).get("p50"), (sb.get("ttft") or {}).get("p50"), "ms", True),
            entry("TTFT P95", (sa.get("ttft") or {}).get("p95"), (sb.get("ttft") or {}).get("p95"), "ms", True),
            entry("ITL P50", (sa.get("itl") or {}).get("p50"), (sb.get("itl") or {}).get("p50"), "ms/tok", True),
            entry("ITL P95", (sa.get("itl") or {}).get("p95"), (sb.get("itl") or {}).get("p95"), "ms/tok", True),
            entry("Prefill", sa.get("prefill_tps"), sb.get("prefill_tps"), "tok/s", False),
            entry("Decode", sa.get("decode_tps"), sb.get("decode_tps"), "tok/s", False),
            entry("Goodput", (sa.get("goodput") or {}).get("goodput_tps"), (sb.get("goodput") or {}).get("goodput_tps"), "tok/s", False),
            entry("VRAM peak", sa.get("vram_peak_mb"), sb.get("vram_peak_mb"), "MiB", True),
            entry("GPU energy", sa.get("gpu_energy_j"), sb.get("gpu_energy_j"), "J", True),
            entry("Tokens / J (GPU)", sa.get("tokens_per_joule"), sb.get("tokens_per_joule"), "tok/J", False),
            entry("Task success", sa.get("task_success_pct"), sb.get("task_success_pct"), "%", False),
        ],
    }


def read_baseline_quant_loss(baselines_path: Path, active_model: str | None = None, active_quant: str | None = None) -> dict[str, Any]:
    """Return real quantization accuracy loss ONLY when an external Q8_0+ baseline exists."""
    if not baselines_path.exists() or baselines_path.stat().st_size == 0:
        return {
            "value": None,
            "tag": "na",
            "sub": "No Q8_0+ baseline (run Kaggle script)",
            "baseline_quant": None,
            "n": 0,
        }
    try:
        items = json.loads(baselines_path.read_text(encoding="utf-8"))
        if not isinstance(items, list) or not items:
            return {"value": None, "tag": "na", "sub": "No baseline entries", "baseline_quant": None, "n": 0}
        # Match active model/quant first, else pick latest valid baseline record.
        chosen = None
        for rec in reversed(items):
            if active_model and rec.get("model") != active_model:
                continue
            if active_quant and rec.get("quant") and rec.get("quant") != active_quant:
                continue
            if rec.get("baseline_quant") and rec.get("n", 0) > 0 and rec.get("baseline_score") is not None and rec.get("quant_score") is not None:
                chosen = rec
                break
        if chosen is None:
            return {
                "value": None,
                "tag": "na",
                "sub": "Need matching Q8_0+ baseline eval",
                "baseline_quant": None,
                "n": 0,
            }
        loss_pp = round((float(chosen["quant_score"]) - float(chosen["baseline_score"])) * 100.0, 1)
        bq = str(chosen["baseline_quant"])
        n = int(chosen["n"])
        return {
            "value": loss_pp,
            "tag": "measured",
            "sub": f"vs {bq} (n={n}): {chosen['quant_score']:.2%} vs {chosen['baseline_score']:.2%}",
            "baseline_quant": bq,
            "n": n,
        }
    except Exception:
        return {"value": None, "tag": "na", "sub": "Baseline file unreadable", "baseline_quant": None, "n": 0}
