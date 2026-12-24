"""Unified backend adapter interface for LeanLLM v0.1.0.

Supports three backend adapters behind one gateway interface:
  - llamacpp (managed or attach): llama-server with /v1/*, /health, /props, /metrics
  - ollama   (attach):            Ollama with /v1/* plus loopback pass-through /api/chat, /api/generate, /api/tags
  - openai   (attach):            Generic OpenAI-compatible server (/v1/chat/completions, /v1/models)

Design invariants:
  1. Show only what the backend really reports; missing metrics are None with an explicit N/A reason.
  2. Never mutate client prompts, tools, or sampling unless config explicitly opts in.
  3. Context guard checks real context size, warns at >=80%, and errors clearly instead of silent trimming.
"""

from __future__ import annotations

import ipaddress
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlparse


@dataclass(frozen=True)
class BackendCapabilities:
    backend_type: str
    mode: str  # "managed" | "attach"
    gateway_timing: bool = True
    token_counts: str = "yes"  # "yes" | "if_usage_returned"
    prefill_decode_speed: str = "na"  # "timings" | "ollama_api_durations" | "na"
    cached_prompt_tokens: str = "na"  # "cache_n" | "prompt_eval_cached_count" | "if_reported" | "na"
    queue_preemption_kv: str = "na"  # "metrics_if_present" | "na"
    local_hardware_telemetry: bool = True
    ollama_native_passthrough: bool = False
    props_context_discovery: bool = False


@dataclass(frozen=True)
class MetricValue:
    value: Any
    available: bool
    reason: str | None = None
    estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value if self.available else None,
            "display": self.value if self.available else "N/A",
            "available": self.available,
            "reason": self.reason,
            "estimated": self.estimated,
        }


@dataclass(frozen=True)
class ContextGuardResult:
    ok: bool
    context_limit: int | None
    prompt_tokens: int
    utilization_pct: float | None
    warning: str | None = None
    error: str | None = None
    action: str = "allow"  # "allow" | "warn" | "compact" | "reject"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OllamaContextCheck:
    context_length: int | None
    is_default_4k: bool
    warning: str | None = None
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_loopback_url(url: str) -> bool:
    """Return True if the URL host resolves to a loopback address."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").strip().lower()
    except Exception:
        return False
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def evaluate_context_guard(
    prompt_tokens: int,
    context_limit: int | None,
    *,
    warn_ratio: float = 0.80,
    allow_compaction: bool = False,
) -> ContextGuardResult:
    """Guard against silent context trimming.

    - If context_limit is unknown: allow with warning that context limit is unknown.
    - If prompt_tokens > context_limit: return action='compact' if allow_compaction else 'reject' with clear error.
    - If prompt_tokens >= warn_ratio * context_limit: return action='warn' with warning message.
    """
    if not context_limit or context_limit <= 0:
        return ContextGuardResult(
            ok=True,
            context_limit=None,
            prompt_tokens=prompt_tokens,
            utilization_pct=None,
            warning="Context limit unknown for active backend; cannot enforce 80% warning.",
            action="allow",
        )
    util = round((prompt_tokens / context_limit) * 100.0, 2)
    if prompt_tokens > context_limit:
        if allow_compaction:
            return ContextGuardResult(
                ok=True,
                context_limit=context_limit,
                prompt_tokens=prompt_tokens,
                utilization_pct=util,
                warning=(
                    f"Prompt ({prompt_tokens} tokens) exceeds context limit ({context_limit}); "
                    "opt-in compaction triggered."
                ),
                action="compact",
            )
        return ContextGuardResult(
            ok=False,
            context_limit=context_limit,
            prompt_tokens=prompt_tokens,
            utilization_pct=util,
            error=(
                f"Prompt length ({prompt_tokens} tokens) exceeds backend context limit "
                f"({context_limit} tokens). Refusing silent trimming; shorten input or enable opt-in compaction."
            ),
            action="reject",
        )
    if prompt_tokens >= int(context_limit * warn_ratio):
        return ContextGuardResult(
            ok=True,
            context_limit=context_limit,
            prompt_tokens=prompt_tokens,
            utilization_pct=util,
            warning=f"Context utilization at {util:.1f}% ({prompt_tokens}/{context_limit} tokens).",
            action="warn",
        )
    return ContextGuardResult(
        ok=True,
        context_limit=context_limit,
        prompt_tokens=prompt_tokens,
        utilization_pct=util,
        action="allow",
    )


def inspect_chat_response_reliability(response_json: dict[str, Any]) -> dict[str, Any]:
    """Inspect an OpenAI-compatible chat completion response for finish_reason=length and invalid tool-call JSON."""
    choices = response_json.get("choices") or []
    finish_reason = None
    truncated = False
    tool_calls_total = 0
    invalid_tool_calls: list[dict[str, Any]] = []

    if choices and isinstance(choices[0], dict):
        finish_reason = choices[0].get("finish_reason")
        truncated = finish_reason == "length"
        message = choices[0].get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if isinstance(tool_calls, list):
            for idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    continue
                tool_calls_total += 1
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        if not isinstance(parsed, dict):
                            invalid_tool_calls.append(
                                {"index": idx, "name": fn.get("name"), "reason": "arguments JSON is not an object"}
                            )
                    except json.JSONDecodeError as exc:
                        invalid_tool_calls.append(
                            {"index": idx, "name": fn.get("name"), "reason": f"invalid JSON: {exc.msg}"}
                        )
                elif raw_args is not None and not isinstance(raw_args, dict):
                    invalid_tool_calls.append(
                        {"index": idx, "name": fn.get("name"), "reason": "unexpected arguments type"}
                    )

    return {
        "finish_reason": finish_reason,
        "truncated": truncated,
        "tool_calls_total": tool_calls_total,
        "invalid_tool_call_json": len(invalid_tool_calls) > 0,
        "invalid_tool_calls": invalid_tool_calls,
    }


def check_ollama_context_length(show_payload: dict[str, Any]) -> OllamaContextCheck:
    """Detect Ollama's default 4096 context length and return actionable remediation."""
    ctx_len: int | None = None
    params_text = str(show_payload.get("parameters") or "")
    for line in params_text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].lower() == "num_ctx":
            try:
                ctx_len = int(parts[1])
                break
            except ValueError:
                pass
    if ctx_len is None:
        # Check model_info or explicit num_ctx field; Ollama defaults to 4096 when unset on 6GB GPUs
        if isinstance(show_payload.get("num_ctx"), int):
            ctx_len = int(show_payload["num_ctx"])
        else:
            ctx_len = 4096

    is_default_4k = ctx_len <= 4096
    if is_default_4k:
        return OllamaContextCheck(
            context_length=ctx_len,
            is_default_4k=True,
            warning=(
                f"Ollama context length is {ctx_len} (default 4K on this GPU); "
                "/v1/chat/completions requests cannot raise Ollama's num_ctx."
            ),
            remediation=(
                "Set OLLAMA_CONTEXT_LENGTH=32768 before starting Ollama, "
                "or create a Modelfile with 'PARAMETER num_ctx 32768'."
            ),
        )
    return OllamaContextCheck(context_length=ctx_len, is_default_4k=False)


class BackendAdapter(ABC):
    """Abstract base class for all LeanLLM v0.1.0 backend adapters."""

    def __init__(self, base_url: str, *, mode: str = "attach", engine_api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.mode = mode
        self._engine_api_key = engine_api_key
        self._is_local = is_loopback_url(self.base_url)

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        ...

    @property
    def backend_type(self) -> str:
        return self.capabilities.backend_type

    def upstream_headers(self, *, passthrough_ollama_native: bool = False) -> dict[str, str]:
        """Build upstream auth headers. Ollama native pass-through NEVER adds credentials."""
        if passthrough_ollama_native:
            return {}
        if self._engine_api_key:
            return {"Authorization": f"Bearer {self._engine_api_key}"}
        return {}

    def health_path(self) -> str:
        return "/health"

    def models_path(self) -> str:
        return "/v1/models"

    def chat_completions_path(self) -> str:
        return "/v1/chat/completions"

    @abstractmethod
    def extract_metrics(
        self,
        response_json: dict[str, Any] | None,
        *,
        ttft_ms: float | None,
        itl_ms: float | None,
        total_ms: float | None,
        route: str = "/v1/chat/completions",
    ) -> dict[str, dict[str, Any]]:
        """Extract truthful per-turn metrics with explicit N/A reasons for missing values."""
        ...

    def descriptor(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "mode": self.mode,
            "base_url": self.base_url,
            "is_local": self._is_local,
            "capabilities": asdict(self.capabilities),
        }


class LlamaCppAdapter(BackendAdapter):
    """Adapter for llama.cpp llama-server (managed or attach mode)."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_type="llamacpp",
            mode=self.mode,
            gateway_timing=True,
            token_counts="yes",
            prefill_decode_speed="timings",
            cached_prompt_tokens="cache_n",
            queue_preemption_kv="metrics_if_present",
            local_hardware_telemetry=self._is_local,
            ollama_native_passthrough=False,
            props_context_discovery=True,
        )

    def extract_metrics(
        self,
        response_json: dict[str, Any] | None,
        *,
        ttft_ms: float | None,
        itl_ms: float | None,
        total_ms: float | None,
        route: str = "/v1/chat/completions",
    ) -> dict[str, dict[str, Any]]:
        body = response_json or {}
        usage = body.get("usage") or {}
        timings = body.get("timings") or {}

        prompt_tok = usage.get("prompt_tokens")
        if prompt_tok is None:
            prompt_tok = timings.get("prompt_n")
        comp_tok = usage.get("completion_tokens")
        if comp_tok is None:
            comp_tok = timings.get("predicted_n")

        prefill_tps = timings.get("prompt_per_second")
        decode_tps = timings.get("predicted_per_second")
        cache_n = timings.get("cache_n")

        return {
            "ttft_ms": MetricValue(ttft_ms, ttft_ms is not None, None if ttft_ms is not None else "Not measured").to_dict(),
            "itl_ms": MetricValue(itl_ms, itl_ms is not None, None if itl_ms is not None else "Single-chunk or non-streaming").to_dict(),
            "total_ms": MetricValue(total_ms, total_ms is not None, None if total_ms is not None else "Not measured").to_dict(),
            "prompt_tokens": MetricValue(prompt_tok, prompt_tok is not None, None if prompt_tok is not None else "Backend did not return prompt_tokens").to_dict(),
            "completion_tokens": MetricValue(comp_tok, comp_tok is not None, None if comp_tok is not None else "Backend did not return completion_tokens").to_dict(),
            "prefill_tps": MetricValue(prefill_tps, prefill_tps is not None, None if prefill_tps is not None else "llama.cpp timings.prompt_per_second absent").to_dict(),
            "decode_tps": MetricValue(decode_tps, decode_tps is not None, None if decode_tps is not None else "llama.cpp timings.predicted_per_second absent").to_dict(),
            "cached_prompt_tokens": MetricValue(cache_n, cache_n is not None, None if cache_n is not None else "llama.cpp timings.cache_n absent").to_dict(),
        }


class OllamaAdapter(BackendAdapter):
    """Adapter for Ollama (attach mode; supports /v1/* and loopback-only /api/* pass-through)."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_type="ollama",
            mode="attach",
            gateway_timing=True,
            token_counts="yes",
            prefill_decode_speed="ollama_api_durations",
            cached_prompt_tokens="prompt_eval_cached_count",
            queue_preemption_kv="na",
            local_hardware_telemetry=self._is_local,
            ollama_native_passthrough=True,
            props_context_discovery=False,
        )

    def health_path(self) -> str:
        return "/api/tags"

    def extract_metrics(
        self,
        response_json: dict[str, Any] | None,
        *,
        ttft_ms: float | None,
        itl_ms: float | None,
        total_ms: float | None,
        route: str = "/v1/chat/completions",
    ) -> dict[str, dict[str, Any]]:
        body = response_json or {}
        is_native = route.startswith("/api/")

        if is_native:
            prompt_tok = body.get("prompt_eval_count")
            comp_tok = body.get("eval_count")
            p_dur_ns = body.get("prompt_eval_duration")
            e_dur_ns = body.get("eval_duration")
            prefill_tps = (
                round(prompt_tok / (p_dur_ns / 1e9), 2)
                if prompt_tok is not None and p_dur_ns and p_dur_ns > 0
                else None
            )
            decode_tps = (
                round(comp_tok / (e_dur_ns / 1e9), 2)
                if comp_tok is not None and e_dur_ns and e_dur_ns > 0
                else None
            )
            cached = body.get("prompt_eval_cached_count")
            prefill_reason = None if prefill_tps is not None else "Ollama duration fields absent"
            decode_reason = None if decode_tps is not None else "Ollama duration fields absent"
            cache_reason = None if cached is not None else "Ollama prompt_eval_cached_count absent"
        else:
            usage = body.get("usage") or {}
            prompt_tok = usage.get("prompt_tokens")
            comp_tok = usage.get("completion_tokens")
            prefill_tps = None
            decode_tps = None
            cached = None
            prefill_reason = "Ollama only reports prefill/decode duration on native /api/* routes"
            decode_reason = "Ollama only reports prefill/decode duration on native /api/* routes"
            cache_reason = "Ollama only reports prompt_eval_cached_count on native /api/* routes"

        return {
            "ttft_ms": MetricValue(ttft_ms, ttft_ms is not None, None if ttft_ms is not None else "Not measured").to_dict(),
            "itl_ms": MetricValue(itl_ms, itl_ms is not None, None if itl_ms is not None else "Single-chunk or non-streaming").to_dict(),
            "total_ms": MetricValue(total_ms, total_ms is not None, None if total_ms is not None else "Not measured").to_dict(),
            "prompt_tokens": MetricValue(prompt_tok, prompt_tok is not None, None if prompt_tok is not None else "Token count not returned").to_dict(),
            "completion_tokens": MetricValue(comp_tok, comp_tok is not None, None if comp_tok is not None else "Token count not returned").to_dict(),
            "prefill_tps": MetricValue(prefill_tps, prefill_tps is not None, prefill_reason).to_dict(),
            "decode_tps": MetricValue(decode_tps, decode_tps is not None, decode_reason).to_dict(),
            "cached_prompt_tokens": MetricValue(cached, cached is not None, cache_reason).to_dict(),
        }


class OpenAICompatAdapter(BackendAdapter):
    """Adapter for any generic OpenAI-compatible server."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_type="openai",
            mode="attach",
            gateway_timing=True,
            token_counts="if_usage_returned",
            prefill_decode_speed="na",
            cached_prompt_tokens="if_reported",
            queue_preemption_kv="na",
            local_hardware_telemetry=self._is_local,
            ollama_native_passthrough=False,
            props_context_discovery=False,
        )

    def health_path(self) -> str:
        return "/v1/models"

    def extract_metrics(
        self,
        response_json: dict[str, Any] | None,
        *,
        ttft_ms: float | None,
        itl_ms: float | None,
        total_ms: float | None,
        route: str = "/v1/chat/completions",
    ) -> dict[str, dict[str, Any]]:
        body = response_json or {}
        usage = body.get("usage") or {}
        prompt_tok = usage.get("prompt_tokens")
        comp_tok = usage.get("completion_tokens")
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None

        return {
            "ttft_ms": MetricValue(ttft_ms, ttft_ms is not None, None if ttft_ms is not None else "Not measured").to_dict(),
            "itl_ms": MetricValue(itl_ms, itl_ms is not None, None if itl_ms is not None else "Single-chunk or non-streaming").to_dict(),
            "total_ms": MetricValue(total_ms, total_ms is not None, None if total_ms is not None else "Not measured").to_dict(),
            "prompt_tokens": MetricValue(prompt_tok, prompt_tok is not None, None if prompt_tok is not None else "usage.prompt_tokens not returned by OpenAI backend").to_dict(),
            "completion_tokens": MetricValue(comp_tok, comp_tok is not None, None if comp_tok is not None else "usage.completion_tokens not returned by OpenAI backend").to_dict(),
            "prefill_tps": MetricValue(None, False, "OpenAI-compatible backends do not report prefill speed").to_dict(),
            "decode_tps": MetricValue(None, False, "OpenAI-compatible backends do not report decode speed").to_dict(),
            "cached_prompt_tokens": MetricValue(cached, cached is not None, None if cached is not None else "usage.prompt_tokens_details.cached_tokens not reported").to_dict(),
        }


def create_adapter(
    backend_type: str,
    base_url: str,
    *,
    mode: str = "attach",
    engine_api_key: str | None = None,
) -> BackendAdapter:
    """Factory for LeanLLM backend adapters."""
    key = (backend_type or "").strip().lower()
    if key in {"llamacpp", "llama_cpp", "llama.cpp"}:
        return LlamaCppAdapter(base_url, mode=mode, engine_api_key=engine_api_key)
    if key == "ollama":
        return OllamaAdapter(base_url, mode="attach", engine_api_key=None)
    if key in {"openai", "openai-compatible", "openai_compatible"}:
        return OpenAICompatAdapter(base_url, mode="attach", engine_api_key=engine_api_key)
    raise ValueError(f"Unsupported backend_type: {backend_type!r}. Expected 'llamacpp', 'ollama', or 'openai'.")
