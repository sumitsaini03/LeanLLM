"""LeanLLM-6GB Local Telemetry Bridge & OpenAI-Compatible Proxy.

Runs on 127.0.0.1:8787 (default):
  - GET  /                     -> serves server/static/index.html
  - GET  /api/hardware         -> live GPU (pynvml -> nvidia-smi fallback) & RAM (psutil)
  - GET  /api/engine/metrics   -> normalized llama.cpp /metrics or Strata /v1/telemetry
  - GET  /api/recent_runs      -> recent rows from benchmarks/results.csv
  - GET  /api/events           -> SSE live stream of qagent turns through /v1/chat/completions
  - GET/POST /api/active_engine-> read or switch active local engine (llama_cpp | strata)
  - GET  /health, /v1/models, /props -> pass-through for qagent health & n_ctx discovery
  - POST /v1/chat/completions  -> streaming SSE & non-streaming proxy with exact TTFT/TPOT/TPS/tool counting
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import psutil
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
DEFAULT_CSV_PATH = REPO_ROOT / "benchmarks" / "results.csv"

ENGINE_URLS: dict[str, str] = {
    "llama_cpp": os.environ.get("LLAMA_CPP_URL", "http://127.0.0.1:8080").rstrip("/"),
    "strata": os.environ.get("STRATA_URL", "http://127.0.0.1:8095").rstrip("/"),
}

ENGINE_LABELS: dict[str, str] = {
    "llama_cpp": "llama.cpp",
    "strata": "Strata PLE",
}

CSV_COLUMNS = [
    "timestamp",
    "engine",
    "model",
    "quant",
    "kv",
    "ctx",
    "stream",
    "ttft_ms",
    "tpot_ms",
    "prefill_tps",
    "decode_tps",
    "prompt_tokens",
    "completion_tokens",
    "tool_calls",
    "vram_used_mb",
    "vram_total_mb",
    "gpu_util_pct",
    "gpu_temp_c",
    "ram_used_gb",
    "source",
]

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)

_csv_lock = threading.Lock()
_nvml_state: dict[str, Any] = {"initialized": False, "failed": False, "module": None, "handle": None}


@dataclass
class BridgeState:
    active_engine: str = os.environ.get("LEANLLM_DEFAULT_ENGINE", "llama_cpp")
    csv_path: Path = field(
        default_factory=lambda: Path(os.environ.get("LEANLLM_RESULTS_CSV", str(DEFAULT_CSV_PATH)))
    )
    engine_urls: dict[str, str] = field(default_factory=lambda: dict(ENGINE_URLS))
    subscribers: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list)
    last_turn: dict[str, Any] | None = None
    _sub_lock: threading.Lock = field(default_factory=threading.Lock)

    def normalize_engine(self, engine: str | None) -> str:
        if not engine:
            return self.active_engine if self.active_engine in self.engine_urls else "llama_cpp"
        key = engine.strip().lower().replace("-", "_").replace(".", "_")
        if key in ("llama", "llama_cpp", "llamacpp"):
            return "llama_cpp"
        if key in ("strata", "strata_ple"):
            return "strata"
        raise HTTPException(status_code=400, detail=f"Unsupported engine '{engine}'. Expected llama_cpp or strata.")

    def add_subscriber(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._sub_lock:
            self.subscribers.append(q)
        return q

    def remove_subscriber(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._sub_lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def publish_event(self, event: dict[str, Any]) -> None:
        if event.get("type") in ("turn_done", "turn_error"):
            self.last_turn = event
        with self._sub_lock:
            subs = list(self.subscribers)
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass


STATE = BridgeState()
app = FastAPI(title="LeanLLM-6GB Telemetry Bridge", version="1.0.0")


# ---------------------------------------------------------------------------
# Hardware telemetry (pynvml -> nvidia-smi fallback -> graceful unavailable)
# ---------------------------------------------------------------------------

def _read_gpu_pynvml() -> dict[str, Any] | None:
    if _nvml_state["failed"]:
        return None
    try:
        if not _nvml_state["initialized"]:
            import pynvml  # type: ignore[import-untyped]

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            _nvml_state.update({"initialized": True, "module": pynvml, "handle": handle})

        pynvml = _nvml_state["module"]
        handle = _nvml_state["handle"]
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        used_mb = round(mem.used / (1024 * 1024))
        total_mb = round(mem.total / (1024 * 1024))
        return {
            "gpu_name": gpu_name,
            "vram_used_mb": used_mb,
            "vram_total_mb": total_mb,
            "vram_free_mb": max(0, total_mb - used_mb),
            "gpu_util_pct": int(util.gpu),
            "gpu_temp_c": round(float(temp), 1),
            "gpu_source": "pynvml",
        }
    except Exception:
        _nvml_state["failed"] = True
        return None


def _read_gpu_nvidia_smi() -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None
        used_mb = round(float(parts[1]))
        total_mb = round(float(parts[2]))
        return {
            "gpu_name": parts[0],
            "vram_used_mb": used_mb,
            "vram_total_mb": total_mb,
            "vram_free_mb": max(0, total_mb - used_mb),
            "gpu_util_pct": round(float(parts[3])),
            "gpu_temp_c": round(float(parts[4]), 1),
            "gpu_source": "nvidia-smi",
        }
    except Exception:
        return None


def get_hardware_metrics() -> dict[str, Any]:
    """Return real-time GPU and host RAM metrics with resilient fallbacks."""
    gpu = _read_gpu_pynvml() or _read_gpu_nvidia_smi() or {
        "gpu_name": "unavailable",
        "vram_used_mb": None,
        "vram_total_mb": None,
        "vram_free_mb": None,
        "gpu_util_pct": None,
        "gpu_temp_c": None,
        "gpu_source": "unavailable",
    }

    try:
        vm = psutil.virtual_memory()
        ram_used_gb = round(vm.used / (1024 ** 3), 2)
        ram_total_gb = round(vm.total / (1024 ** 3), 2)
    except Exception:
        ram_used_gb = None
        ram_total_gb = None

    return {
        **gpu,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Engine metric parsers
# ---------------------------------------------------------------------------

def parse_prometheus_metrics(text: str) -> dict[str, Any]:
    """Parse llama-server Prometheus /metrics text into normalized fields."""
    raw: dict[str, float] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(stripped)
        if match:
            raw[match.group(1)] = float(match.group(2))

    def pick(*keys: str) -> float | None:
        for k in keys:
            if k in raw:
                return raw[k]
        return None

    decode_tps = pick("llamacpp:predicted_tokens_seconds", "predicted_tokens_seconds")
    prefill_tps = pick("llamacpp:prompt_tokens_seconds", "prompt_tokens_seconds")
    kv_ratio = pick("llamacpp:kv_cache_usage_ratio", "kv_cache_usage_ratio")
    kv_tokens = pick("llamacpp:kv_cache_tokens", "kv_cache_tokens")
    processing = pick("llamacpp:requests_processing", "requests_processing")
    deferred = pick("llamacpp:requests_deferred", "requests_deferred")
    prompt_total = pick("llamacpp:prompt_tokens_total", "prompt_tokens_total")
    predicted_total = pick("llamacpp:tokens_predicted_total", "tokens_predicted_total")

    return {
        "status": "online",
        "engine": "llama_cpp",
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "ttft_ms": None,
        "tpot_ms": round(1000.0 / decode_tps, 2) if decode_tps and decode_tps > 0 else None,
        "kv_cache_usage_ratio": round(kv_ratio, 4) if kv_ratio is not None else None,
        "kv_cache_tokens": int(kv_tokens) if kv_tokens is not None else None,
        "requests_processing": int(processing) if processing is not None else None,
        "requests_deferred": int(deferred) if deferred is not None else None,
        "prompt_tokens_total": int(prompt_total) if prompt_total is not None else None,
        "tokens_predicted_total": int(predicted_total) if predicted_total is not None else None,
    }


def _opt_float(obj: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        val = obj.get(k)
        if val is None or val == "":
            continue
        try:
            return float(val)
        except (TypeError, ValueError):
            continue
    return None


def parse_strata_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize Strata /v1/telemetry JSON (flat or nested timings/telemetry)."""
    nested: dict[str, Any] = {}
    for key in ("telemetry", "timings", "metrics"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            nested = {**nested, **candidate}
    merged = {**payload, **nested}

    decode_tps = _opt_float(merged, "decode_tps", "predicted_per_second", "tokens_per_second", "tps")
    prefill_tps = _opt_float(merged, "prefill_tps", "prompt_per_second")
    ttft_ms = _opt_float(merged, "ttft_ms", "prompt_ms")
    tpot_ms = _opt_float(merged, "tpot_ms", "itl_ms", "predicted_per_token_ms")
    if tpot_ms is None and decode_tps and decode_tps > 0:
        tpot_ms = 1000.0 / decode_tps
    vram_mb = _opt_float(merged, "vram_mb", "vram_used_mb")
    ple_ms = _opt_float(merged, "ple_latency_ms", "ple_ms", "mmap_latency_ms")
    kv_ratio = _opt_float(merged, "kv_cache_usage_ratio", "kv_usage")

    return {
        "status": "online",
        "engine": "strata",
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "vram_mb": round(vram_mb) if vram_mb is not None else None,
        "ple_latency_ms": round(ple_ms, 3) if ple_ms is not None else None,
        "kv_cache_usage_ratio": round(kv_ratio, 4) if kv_ratio is not None else None,
    }


# ---------------------------------------------------------------------------
# CSV logging & recent runs reader
# ---------------------------------------------------------------------------

def append_benchmark_row(row: dict[str, Any], csv_path: Path | None = None) -> None:
    """Append one verified benchmark row to benchmarks/results.csv safely."""
    if os.environ.get("LEANLLM_DISABLE_CSV_LOG") == "1":
        return
    target = csv_path or STATE.csv_path
    with _csv_lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_header = not target.exists() or target.stat().st_size == 0
        with target.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            clean = {col: ("" if row.get(col) is None else row.get(col)) for col in CSV_COLUMNS}
            writer.writerow(clean)


def read_recent_runs(limit: int = 50, csv_path: Path | None = None) -> list[dict[str, Any]]:
    target = csv_path or STATE.csv_path
    if not target.exists() or target.stat().st_size == 0:
        return []
    with _csv_lock:
        with target.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    recent = rows[-limit:][::-1]

    def conv_num(val: str | None) -> float | None:
        if val is None or val == "":
            return None
        try:
            return float(val)
        except ValueError:
            return None

    normalized: list[dict[str, Any]] = []
    for r in recent:
        normalized.append({
            "timestamp": r.get("timestamp", ""),
            "engine": r.get("engine", ""),
            "model": r.get("model", ""),
            "quant": r.get("quant", ""),
            "kv": r.get("kv", ""),
            "ctx": int(conv_num(r.get("ctx")) or 0) or None,
            "stream": r.get("stream", ""),
            "ttft_ms": conv_num(r.get("ttft_ms")),
            "tpot_ms": conv_num(r.get("tpot_ms")),
            "prefill_tps": conv_num(r.get("prefill_tps")),
            "decode_tps": conv_num(r.get("decode_tps")),
            "prompt_tokens": int(conv_num(r.get("prompt_tokens")) or 0) or None,
            "completion_tokens": int(conv_num(r.get("completion_tokens")) or 0) or None,
            "tool_calls": int(conv_num(r.get("tool_calls")) or 0),
            "vram_used_mb": conv_num(r.get("vram_used_mb")),
            "vram_total_mb": conv_num(r.get("vram_total_mb")),
            "gpu_util_pct": conv_num(r.get("gpu_util_pct")),
            "gpu_temp_c": conv_num(r.get("gpu_temp_c")),
            "ram_used_gb": conv_num(r.get("ram_used_gb")),
            "source": r.get("source", "proxy"),
        })
    return normalized


# ---------------------------------------------------------------------------
# Proxy measurement helpers
# ---------------------------------------------------------------------------

def _prompt_preview(body: dict[str, Any]) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                text = " ".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            else:
                text = str(content)
            return text.strip().replace("\r\n", " ").replace("\n", " ")[:240]
    return ""


def _compute_metrics(
    *,
    t0: float,
    t_first: float | None,
    t_end: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    timings: dict[str, Any] | None,
) -> dict[str, float | None]:
    total_ms = max(0.1, (t_end - t0) * 1000.0)
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else total_ms
    gen_ms = max(0.0, (t_end - t_first) * 1000.0) if t_first is not None else 0.0

    timings = timings or {}
    prefill_tps = _opt_float(timings, "prompt_per_second")
    decode_tps = _opt_float(timings, "predicted_per_second")
    t_prompt_ms = _opt_float(timings, "prompt_ms")
    t_pred_ms = _opt_float(timings, "predicted_ms")

    if t_prompt_ms is not None and t_prompt_ms > 0 and t_first is None:
        ttft_ms = t_prompt_ms
    if prefill_tps is None and prompt_tokens and ttft_ms > 0:
        prefill_tps = prompt_tokens / (ttft_ms / 1000.0)
    if decode_tps is None and completion_tokens:
        if t_pred_ms and t_pred_ms > 0:
            decode_tps = completion_tokens / (t_pred_ms / 1000.0)
        elif gen_ms > 0 and completion_tokens > 1:
            decode_tps = (completion_tokens - 1) / (gen_ms / 1000.0)
        elif total_ms > 0:
            decode_tps = completion_tokens / (total_ms / 1000.0)

    tpot_ms = None
    if decode_tps and decode_tps > 0:
        tpot_ms = 1000.0 / decode_tps
    elif completion_tokens and completion_tokens > 1 and gen_ms > 0:
        tpot_ms = gen_ms / (completion_tokens - 1)

    return {
        "ttft_ms": round(ttft_ms, 1),
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
    }


def _count_text_tool_calls(text: str) -> int:
    return len(re.findall(r"<tool_call>|<function=", text))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_dashboard() -> FileResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="server/static/index.html not found")
    return FileResponse(STATIC_INDEX, media_type="text/html; charset=utf-8")


@app.get("/api/hardware")
async def api_hardware() -> dict[str, Any]:
    return await asyncio.to_thread(get_hardware_metrics)


@app.get("/api/active_engine")
async def get_active_engine() -> dict[str, Any]:
    return {
        "engine": STATE.active_engine,
        "url": STATE.engine_urls[STATE.active_engine],
        "engines": STATE.engine_urls,
    }


@app.post("/api/active_engine")
async def set_active_engine(request: Request) -> dict[str, Any]:
    body = await request.json()
    engine = STATE.normalize_engine(body.get("engine"))
    STATE.active_engine = engine
    STATE.publish_event({
        "type": "engine_switched",
        "engine": engine,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return {"engine": engine, "url": STATE.engine_urls[engine]}


@app.get("/api/engine/metrics")
async def api_engine_metrics(engine: str | None = Query(default=None)) -> dict[str, Any]:
    eng = STATE.normalize_engine(engine)
    base_url = STATE.engine_urls[eng]
    endpoint = f"{base_url}/metrics" if eng == "llama_cpp" else f"{base_url}/v1/telemetry"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(2.0, connect=0.6)) as client:
            resp = await client.get(endpoint)
        if resp.status_code != 200:
            return {"status": "offline", "engine": eng, "url": base_url, "http_status": resp.status_code}
        if eng == "llama_cpp":
            parsed = parse_prometheus_metrics(resp.text)
        else:
            parsed = parse_strata_telemetry(resp.json())
        parsed["url"] = base_url
        return parsed
    except Exception:
        return {"status": "offline", "engine": eng, "url": base_url}


@app.get("/api/recent_runs")
async def api_recent_runs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    runs = await asyncio.to_thread(read_recent_runs, limit, STATE.csv_path)
    return {"runs": runs, "last_turn": STATE.last_turn}


@app.get("/api/events")
async def api_events(request: Request) -> StreamingResponse:
    q = STATE.add_subscriber()

    async def event_stream() -> AsyncIterator[str]:
        try:
            init_payload = {
                "type": "connected",
                "engine": STATE.active_engine,
                "last_turn": STATE.last_turn,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            yield f"data: {json.dumps(init_payload)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            STATE.remove_subscriber(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _proxy_get(path: str, engine: str | None = None) -> JSONResponse:
    eng = STATE.normalize_engine(engine)
    base_url = STATE.engine_urls[eng]
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.0, connect=0.8)) as client:
            resp = await client.get(f"{base_url}{path}")
        content_type = resp.headers.get("content-type", "")
        if "application/json" in content_type:
            return JSONResponse(status_code=resp.status_code, content=resp.json())
        return JSONResponse(status_code=resp.status_code, content={"status": resp.text.strip()})
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "offline", "engine": eng, "error": f"Engine at {base_url} unreachable: {exc}"},
        )


@app.get("/health")
async def proxy_health(engine: str | None = Query(default=None)) -> JSONResponse:
    return await _proxy_get("/health", engine)


@app.get("/v1/models")
async def proxy_models(engine: str | None = Query(default=None)) -> JSONResponse:
    return await _proxy_get("/v1/models", engine)


@app.get("/props")
async def proxy_props(engine: str | None = Query(default=None)) -> JSONResponse:
    return await _proxy_get("/props", engine)


@app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request, engine: str | None = Query(default=None)) -> Any:
    header_eng = request.headers.get("x-leanllm-engine")
    eng = STATE.normalize_engine(engine or header_eng)
    base_url = STATE.engine_urls[eng]
    target_url = f"{base_url}/v1/chat/completions"

    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    is_stream = bool(payload.get("stream", False))
    model_name = str(payload.get("model", "qwen4"))
    quant_meta = request.headers.get("x-leanllm-quant", os.environ.get("LEANLLM_QUANT", ""))
    kv_meta = request.headers.get("x-leanllm-kv", os.environ.get("LEANLLM_KV_TYPE", ""))
    ctx_meta = request.headers.get("x-leanllm-ctx", os.environ.get("LEANLLM_CTX", ""))
    prompt_text = _prompt_preview(payload)
    turn_id = f"turn-{int(time.time() * 1000)}"
    t0 = time.perf_counter()

    forward_headers = {"content-type": "application/json"}
    auth = request.headers.get("authorization")
    if auth:
        forward_headers["authorization"] = auth

    STATE.publish_event({
        "type": "turn_start",
        "turn_id": turn_id,
        "engine": eng,
        "model": model_name,
        "stream": is_stream,
        "prompt": prompt_text,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    if not is_stream:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0)) as client:
                resp = await client.post(target_url, content=raw_body, headers=forward_headers)
        except Exception as exc:
            err_msg = f"Engine '{eng}' at {base_url} is offline: {exc}"
            STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": err_msg})
            return JSONResponse(status_code=503, content={"error": {"message": err_msg, "type": "engine_offline"}})

        t_end = time.perf_counter()
        if resp.status_code >= 400:
            err_text = resp.text[:500]
            STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": f"HTTP {resp.status_code}: {err_text}"})
            try:
                return JSONResponse(status_code=resp.status_code, content=resp.json())
            except Exception:
                return JSONResponse(status_code=resp.status_code, content={"error": {"message": err_text}})

        data = resp.json()
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        choices = data.get("choices") if isinstance(data.get("choices"), list) else []
        first_msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        content = str(first_msg.get("content") or "")
        tool_calls_list = first_msg.get("tool_calls") if isinstance(first_msg.get("tool_calls"), list) else []
        tool_call_count = len(tool_calls_list) or _count_text_tool_calls(content)
        prompt_tokens = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None
        completion_tokens = int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else None

        metrics = _compute_metrics(
            t0=t0,
            t_first=None,
            t_end=t_end,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            timings=timings,
        )
        hw = await asyncio.to_thread(get_hardware_metrics)
        ts = datetime.now(timezone.utc).isoformat()

        row = {
            "timestamp": ts,
            "engine": ENGINE_LABELS.get(eng, eng),
            "model": model_name,
            "quant": quant_meta,
            "kv": kv_meta,
            "ctx": ctx_meta,
            "stream": "false",
            "ttft_ms": metrics["ttft_ms"],
            "tpot_ms": metrics["tpot_ms"],
            "prefill_tps": metrics["prefill_tps"],
            "decode_tps": metrics["decode_tps"],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tool_calls": tool_call_count,
            "vram_used_mb": hw["vram_used_mb"],
            "vram_total_mb": hw["vram_total_mb"],
            "gpu_util_pct": hw["gpu_util_pct"],
            "gpu_temp_c": hw["gpu_temp_c"],
            "ram_used_gb": hw["ram_used_gb"],
            "source": "proxy",
        }
        await asyncio.to_thread(append_benchmark_row, row)

        if content:
            STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "text": content[:2000]})
        if tool_call_count:
            names = [
                str(tc.get("function", {}).get("name", ""))
                for tc in tool_calls_list
                if isinstance(tc, dict)
            ]
            STATE.publish_event({"type": "turn_tool_call", "turn_id": turn_id, "count": tool_call_count, "names": names})
        STATE.publish_event({"type": "turn_done", "turn_id": turn_id, **row})
        return JSONResponse(status_code=resp.status_code, content=data)

    # Streaming SSE pass-through
    client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0))
    req = client.build_request("POST", target_url, content=raw_body, headers=forward_headers)
    try:
        upstream = await client.send(req, stream=True)
    except Exception as exc:
        await client.aclose()
        err_msg = f"Engine '{eng}' at {base_url} is offline: {exc}"
        STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": err_msg})
        return JSONResponse(status_code=503, content={"error": {"message": err_msg, "type": "engine_offline"}})

    if upstream.status_code >= 400:
        err_bytes = await upstream.aread()
        await upstream.aclose()
        await client.aclose()
        err_text = err_bytes.decode("utf-8", errors="replace")[:500]
        STATE.publish_event({"type": "turn_error", "turn_id": turn_id, "engine": eng, "error": f"HTTP {upstream.status_code}: {err_text}"})
        try:
            return JSONResponse(status_code=upstream.status_code, content=json.loads(err_text))
        except Exception:
            return JSONResponse(status_code=upstream.status_code, content={"error": {"message": err_text}})

    async def sse_passthrough() -> AsyncIterator[bytes]:
        t_first: float | None = None
        sse_buf = ""
        chunk_count = 0
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        timings: dict[str, Any] = {}
        tool_indices: set[int] = set()
        tool_names: list[str] = []
        content_acc = ""

        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
                sse_buf += chunk.decode("utf-8", errors="replace")
                while "\n" in sse_buf:
                    line, sse_buf = sse_buf.split("\n", 1)
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(evt.get("usage"), dict):
                        u = evt["usage"]
                        if u.get("prompt_tokens") is not None:
                            prompt_tokens = int(u["prompt_tokens"])
                        if u.get("completion_tokens") is not None:
                            completion_tokens = int(u["completion_tokens"])
                    if isinstance(evt.get("timings"), dict):
                        timings = evt["timings"]
                    for ch in evt.get("choices") or []:
                        if not isinstance(ch, dict):
                            continue
                        delta = ch.get("delta") or {}
                        txt = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        tcs = delta.get("tool_calls") or []
                        if (txt or reasoning or tcs) and t_first is None:
                            t_first = time.perf_counter()
                        if txt:
                            chunk_count += 1
                            content_acc += txt
                            STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "text", "text": txt})
                        elif reasoning:
                            chunk_count += 1
                            STATE.publish_event({"type": "turn_delta", "turn_id": turn_id, "kind": "think", "text": reasoning})
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            tool_indices.add(idx)
                            fn_name = (tc.get("function") or {}).get("name")
                            if fn_name and fn_name not in tool_names:
                                tool_names.append(str(fn_name))
                                STATE.publish_event({
                                    "type": "turn_tool_call",
                                    "turn_id": turn_id,
                                    "count": len(tool_indices),
                                    "names": list(tool_names),
                                })
        finally:
            t_end = time.perf_counter()
            await upstream.aclose()
            await client.aclose()
            eff_completion = completion_tokens if completion_tokens is not None else (chunk_count or None)
            tool_call_count = len(tool_indices) or _count_text_tool_calls(content_acc)
            metrics = _compute_metrics(
                t0=t0,
                t_first=t_first,
                t_end=t_end,
                prompt_tokens=prompt_tokens,
                completion_tokens=eff_completion,
                timings=timings,
            )
            hw = await asyncio.to_thread(get_hardware_metrics)
            ts = datetime.now(timezone.utc).isoformat()
            row = {
                "timestamp": ts,
                "engine": ENGINE_LABELS.get(eng, eng),
                "model": model_name,
                "quant": quant_meta,
                "kv": kv_meta,
                "ctx": ctx_meta,
                "stream": "true",
                "ttft_ms": metrics["ttft_ms"],
                "tpot_ms": metrics["tpot_ms"],
                "prefill_tps": metrics["prefill_tps"],
                "decode_tps": metrics["decode_tps"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": eff_completion,
                "tool_calls": tool_call_count,
                "vram_used_mb": hw["vram_used_mb"],
                "vram_total_mb": hw["vram_total_mb"],
                "gpu_util_pct": hw["gpu_util_pct"],
                "gpu_temp_c": hw["gpu_temp_c"],
                "ram_used_gb": hw["ram_used_gb"],
                "source": "proxy",
            }
            await asyncio.to_thread(append_benchmark_row, row)
            STATE.publish_event({"type": "turn_done", "turn_id": turn_id, **row})

    return StreamingResponse(
        sse_passthrough(),
        status_code=upstream.status_code,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("LEANLLM_BRIDGE_HOST", "127.0.0.1")
    port = int(os.environ.get("LEANLLM_BRIDGE_PORT", "8787"))
    uvicorn.run("server.telemetry_bridge:app", host=host, port=port, reload=False)
