"""LeanLLM-6GB Automated KPI Benchmark & Executable Eval Suite.

Sends real OpenAI-compatible streaming requests through the local Telemetry Bridge
(http://127.0.0.1:8787/v1/chat/completions) so every turn updates the live bento
dashboard and appends verified measurements to benchmarks/results.csv.

All coding and tool-call evals use deterministic assertions (no LLM-as-judge).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BRIDGE = "http://127.0.0.1:8787"


class PeakSampler:
    """Polls /api/hardware during a request to record peak VRAM, RAM, power, PCIe, and NVMe."""

    def __init__(self, bridge_url: str, interval: float = 0.05) -> None:
        self.bridge_url = bridge_url.rstrip("/")
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def __enter__(self) -> PeakSampler:
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def _run(self) -> None:
        with httpx.Client(timeout=2.0) as client:
            while not self._stop.is_set():
                try:
                    r = client.get(f"{self.bridge_url}/api/hardware")
                    if r.status_code == 200:
                        self.samples.append(r.json())
                except Exception:
                    pass
                self._stop.wait(self.interval)

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {}

        def _max(key: str) -> float | None:
            vals = [float(s[key]) for s in self.samples if s.get(key) is not None]
            return round(max(vals), 2) if vals else None

        def _avg(key: str) -> float | None:
            vals = [float(s[key]) for s in self.samples if s.get(key) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        return {
            "sample_count": len(self.samples),
            "vram_peak_mb": _max("vram_used_mb"),
            "vram_total_mb": _max("vram_total_mb"),
            "ram_peak_gb": _max("ram_used_gb"),
            "gpu_util_avg_pct": _avg("gpu_util_pct"),
            "gpu_util_peak_pct": _max("gpu_util_pct"),
            "gpu_temp_peak_c": _max("gpu_temp_c"),
            "gpu_power_peak_w": _max("gpu_power_w"),
            "pcie_tx_peak_mbs": _max("pcie_tx_mbs"),
            "pcie_rx_peak_mbs": _max("pcie_rx_mbs"),
            "disk_read_peak_mbs": _max("disk_read_mbs"),
            "disk_write_peak_mbs": _max("disk_write_mbs"),
            "commit_peak_gb": _max("commit_used_gb"),
        }


def stream_chat(
    *,
    bridge_url: str,
    engine: str,
    quant: str,
    kv: str,
    ctx: int,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout_s: float = 300.0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "X-LeanLLM-Engine": engine,
        "X-LeanLLM-Quant": quant,
        "X-LeanLLM-KV": kv,
        "X-LeanLLM-Ctx": str(ctx),
    }
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools:
        body["tools"] = tools

    t0 = time.perf_counter()
    t_first: float | None = None
    content = ""
    reasoning = ""
    tool_calls: dict[int, dict[str, str]] = {}
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    chunks = 0

    with PeakSampler(bridge_url) as sampler:
        with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0)) as client:
            with client.stream(
                "POST",
                f"{bridge_url.rstrip('/')}/v1/chat/completions",
                headers=headers,
                json=body,
            ) as resp:
                if resp.status_code != 200:
                    err = resp.read().decode("utf-8", errors="replace")[:500]
                    return {"ok": False, "error": f"HTTP {resp.status_code}: {err}", "hw": sampler.summary()}
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        evt = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(evt.get("usage"), dict):
                        usage = evt["usage"]
                    if isinstance(evt.get("timings"), dict):
                        timings = evt["timings"]
                    for ch in evt.get("choices") or []:
                        delta = ch.get("delta") or {}
                        txt = delta.get("content") or ""
                        rc = delta.get("reasoning_content") or ""
                        tcs = delta.get("tool_calls") or []
                        if (txt or rc or tcs) and t_first is None:
                            t_first = time.perf_counter()
                        if txt:
                            content += txt
                            chunks += 1
                        if rc:
                            reasoning += rc
                            chunks += 1
                        for tc in tcs:
                            idx = int(tc.get("index", 0))
                            slot = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] = str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
        hw_summary = sampler.summary()

    t_end = time.perf_counter()
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else total_ms
    gen_ms = (t_end - t_first) * 1000.0 if t_first is not None else 0.0
    p_tok = usage.get("prompt_tokens") or timings.get("prompt_n")
    c_tok = usage.get("completion_tokens") or timings.get("predicted_n") or chunks
    prefill_tps = timings.get("prompt_per_second") or (p_tok / (ttft_ms / 1000.0) if p_tok and ttft_ms > 0 else None)
    decode_tps = timings.get("predicted_per_second") or (
        (c_tok - 1) / (gen_ms / 1000.0) if c_tok and c_tok > 1 and gen_ms > 0 else None
    )
    tpot_ms = (1000.0 / decode_tps) if decode_tps and decode_tps > 0 else None

    return {
        "ok": True,
        "content": content,
        "reasoning": reasoning,
        "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
        "ttft_ms": round(ttft_ms, 1),
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "total_ms": round(total_ms, 1),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "timings": timings,
        "usage": usage,
        "hw": hw_summary,
    }


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _run_python_assert(code: str, tests: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code + "\n\n" + tests + "\n")
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            return True, "PASS"
        return False, (proc.stderr or proc.stdout).strip()[:240]
    except Exception as exc:
        return False, str(exc)[:240]
    finally:
        tmp_path.unlink(missing_ok=True)


def run_kpi_suite(args: argparse.Namespace) -> list[dict[str, Any]]:
    medium_context = " ".join(
        f"entry_{i}=vram:{1024 + (i * 13) % 4096}MiB,kv:{(i * 7) % 100}%,tok:{i * 3}"
        for i in range(140)
    )
    prompts = [
        (
            "kpi_short_128",
            "Explain in 4 concise bullet points why matching -ctk and -ctv KV cache types matters on a 6 GB laptop GPU.",
            192,
        ),
        (
            "kpi_prefill_1k",
            f"Analyze the following hardware telemetry log and identify the highest VRAM entry and average KV note briefly:\n{medium_context}",
            128,
        ),
        (
            "kpi_codegen_256",
            "Write a clean Python class RingBuffer with push, pop, and __len__ methods, plus brief docstrings.",
            256,
        ),
    ]
    results: list[dict[str, Any]] = []
    for name, prompt, max_tok in prompts:
        print(f"[KPI] Running {name} ({args.engine}, kv={args.kv}, ctx={args.ctx})...", flush=True)
        res = stream_chat(
            bridge_url=args.bridge,
            engine=args.engine,
            quant=args.quant,
            kv=args.kv,
            ctx=args.ctx,
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tok,
            temperature=0.0,
            timeout_s=args.timeout,
        )
        row = {
            "name": name,
            "ok": res["ok"],
            "ttft_ms": res.get("ttft_ms"),
            "tpot_ms": res.get("tpot_ms"),
            "prefill_tps": res.get("prefill_tps"),
            "decode_tps": res.get("decode_tps"),
            "total_ms": res.get("total_ms"),
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "hw": res.get("hw", {}),
            "error": res.get("error"),
        }
        results.append(row)
        print(
            f"  -> ok={row['ok']} decode={row['decode_tps']} t/s | prefill={row['prefill_tps']} t/s"
            f" | TTFT={row['ttft_ms']} ms | TPOT={row['tpot_ms']} ms | VRAM_peak={row['hw'].get('vram_peak_mb')} MiB"
            f" | NVMe_R={row['hw'].get('disk_read_peak_mbs')} MB/s",
            flush=True,
        )
        if not res["ok"]:
            break
    return results


def run_eval_suite(args: argparse.Namespace) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    # 1. Structured tool call: write_file
    print("[EVAL] 1/5 tool_write_file...", flush=True)
    write_tool = [{
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 text content to a file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    }]
    r1 = stream_chat(
        bridge_url=args.bridge, engine=args.engine, quant=args.quant, kv=args.kv, ctx=args.ctx, model=args.model,
        messages=[{"role": "user", "content": "Call write_file to create hello.py containing print('ok')."}],
        tools=write_tool, max_tokens=192, timeout_s=args.timeout,
    )
    passed, detail = False, r1.get("error", "no tool call emitted")
    if r1["ok"] and r1["tool_calls"]:
        tc = r1["tool_calls"][0]
        try:
            tc_args = json.loads(tc["arguments"])
            passed = tc["name"] == "write_file" and "hello.py" in str(tc_args.get("path", "")) and "print" in str(tc_args.get("content", ""))
            detail = f"name={tc['name']} args={tc_args}"
        except Exception as exc:
            detail = f"invalid JSON args: {exc} raw={tc['arguments'][:120]}"
    elif r1["ok"] and ("<tool_call>" in r1["content"] or "write_file" in r1["content"]):
        detail = f"text fallback only (not structured tool_calls): {r1['content'][:160]}"
    checks.append({"id": "tool_write_file", "passed": passed, "detail": detail, "decode_tps": r1.get("decode_tps"), "ttft_ms": r1.get("ttft_ms")})
    print(f"  -> {'PASS' if passed else 'FAIL'}: {detail[:120]}", flush=True)

    # 2. Structured tool call: run_command
    print("[EVAL] 2/5 tool_shell_cmd...", flush=True)
    shell_tool = [{
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a read-only shell command.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    }]
    r2 = stream_chat(
        bridge_url=args.bridge, engine=args.engine, quant=args.quant, kv=args.kv, ctx=args.ctx, model=args.model,
        messages=[{"role": "user", "content": "Use run_command to check git status."}],
        tools=shell_tool, max_tokens=160, timeout_s=args.timeout,
    )
    passed, detail = False, r2.get("error", "no tool call emitted")
    if r2["ok"] and r2["tool_calls"]:
        tc = r2["tool_calls"][0]
        try:
            tc_args = json.loads(tc["arguments"])
            passed = tc["name"] == "run_command" and "git" in str(tc_args.get("cmd", "")) and "status" in str(tc_args.get("cmd", ""))
            detail = f"name={tc['name']} args={tc_args}"
        except Exception as exc:
            detail = f"invalid JSON args: {exc}"
    checks.append({"id": "tool_shell_cmd", "passed": passed, "detail": detail, "decode_tps": r2.get("decode_tps"), "ttft_ms": r2.get("ttft_ms")})
    print(f"  -> {'PASS' if passed else 'FAIL'}: {detail[:120]}", flush=True)

    # 3. Executable Python codegen: merge_intervals
    print("[EVAL] 3/5 code_merge_intervals...", flush=True)
    r3 = stream_chat(
        bridge_url=args.bridge, engine=args.engine, quant=args.quant, kv=args.kv, ctx=args.ctx, model=args.model,
        messages=[{"role": "user", "content": "Write ONLY a Python code block defining merge_intervals(intervals: list[list[int]]) -> list[list[int]] that merges overlapping and touching intervals and handles empty input."}],
        max_tokens=256, timeout_s=args.timeout,
    )
    passed, detail = False, r3.get("error", "")
    if r3["ok"]:
        code = _extract_python_code(r3["content"])
        tests = (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,4]]) == [[1,4],[5,7]]\n"
        )
        passed, detail = _run_python_assert(code, tests)
    checks.append({"id": "code_merge_intervals", "passed": passed, "detail": detail, "decode_tps": r3.get("decode_tps"), "ttft_ms": r3.get("ttft_ms")})
    print(f"  -> {'PASS' if passed else 'FAIL'}: {detail[:120]}", flush=True)

    # 4. Strict JSON extraction
    print("[EVAL] 4/5 json_schema_strict...", flush=True)
    r4 = stream_chat(
        bridge_url=args.bridge, engine=args.engine, quant=args.quant, kv=args.kv, ctx=args.ctx, model=args.model,
        messages=[{"role": "user", "content": 'Return ONLY raw JSON (no markdown fences, no commentary) with keys "gpu" (string), "vram_mb" (int), "compute_cap" (string) extracted from: NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB, 8.6.'}],
        max_tokens=128, timeout_s=args.timeout,
    )
    passed, detail = False, r4.get("error", "")
    if r4["ok"]:
        raw = r4["content"].strip()
        try:
            obj = json.loads(raw)
            passed = (
                isinstance(obj, dict)
                and "3050" in str(obj.get("gpu", ""))
                and obj.get("vram_mb") == 6144
                and str(obj.get("compute_cap", "")) == "8.6"
            )
            detail = f"parsed={obj}"
        except Exception as exc:
            detail = f"strict JSON parse failed: {exc} raw={raw[:140]}"
    checks.append({"id": "json_schema_strict", "passed": passed, "detail": detail, "decode_tps": r4.get("decode_tps"), "ttft_ms": r4.get("ttft_ms")})
    print(f"  -> {'PASS' if passed else 'FAIL'}: {detail[:120]}", flush=True)

    # 5. Bug-fix executable test
    print("[EVAL] 5/5 code_bugfix_binary_search...", flush=True)
    r5 = stream_chat(
        bridge_url=args.bridge, engine=args.engine, quant=args.quant, kv=args.kv, ctx=args.ctx, model=args.model,
        messages=[{"role": "user", "content": (
            "Fix the bug(s) in this Python function and return ONLY a Python code block:\n"
            "def binary_search(nums, target):\n"
            "    lo, hi = 0, len(nums)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        )}],
        max_tokens=256, timeout_s=args.timeout,
    )
    passed, detail = False, r5.get("error", "")
    if r5["ok"]:
        code = _extract_python_code(r5["content"])
        tests = (
            "assert binary_search([], 1) == -1\n"
            "assert binary_search([5], 5) == 0\n"
            "assert binary_search([5], 2) == -1\n"
            "assert binary_search([1,3,5,7,9], 1) == 0\n"
            "assert binary_search([1,3,5,7,9], 9) == 4\n"
            "assert binary_search([1,3,5,7,9], 6) == -1\n"
            "assert binary_search([1,2], 2) == 1\n"
        )
        passed, detail = _run_python_assert(code, tests)
    checks.append({"id": "code_bugfix_binary_search", "passed": passed, "detail": detail, "decode_tps": r5.get("decode_tps"), "ttft_ms": r5.get("ttft_ms")})
    print(f"  -> {'PASS' if passed else 'FAIL'}: {detail[:120]}", flush=True)

    return checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=DEFAULT_BRIDGE)
    ap.add_argument("--engine", default="llama_cpp", choices=["llama_cpp", "strata"])
    ap.add_argument("--quant", default="AD-IQ4_XS")
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--mode", default="both", choices=["kpi", "eval", "both"])
    ap.add_argument("--out", default=str(REPO_ROOT / "benchmarks" / "eval_runs.jsonl"))
    args = ap.parse_args()

    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "engine": args.engine,
        "quant": args.quant,
        "kv": args.kv,
        "ctx": args.ctx,
        "model": args.model,
        "kpi": [],
        "evals": [],
    }
    if args.mode in ("kpi", "both"):
        record["kpi"] = run_kpi_suite(args)
    if args.mode in ("eval", "both"):
        record["evals"] = run_eval_suite(args)
        passed = sum(1 for c in record["evals"] if c["passed"])
        record["eval_score"] = f"{passed}/{len(record['evals'])}"
        print(f"[EVAL SCORE] {args.engine} {args.quant} {args.kv}@{args.ctx}: {record['eval_score']}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
