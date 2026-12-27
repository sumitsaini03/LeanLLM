"""Unified backend adapter interface for LeanLLM v0.1.0.

Supports three backend adapters behind one gateway interface:
  - llamacpp (managed or attach): llama-server with /v1/*, /health, /props, /metrics
  - ollama   (attach):            Ollama with /v1/* plus loopback pass-through /api/chat, /api/generate, /api/tags, /api/ps
  - openai   (attach):            Generic OpenAI-compatible server (/v1/chat/completions, /v1/models)

Design invariants:
  1. Show only what the backend really reports; missing metrics are None with an explicit N/A reason.
  2. Never mutate client prompts, tools, or sampling unless config explicitly opts in.
  3. Context guard checks real context size + max_tokens reservation, warns at >=80%,
     and errors clearly instead of silent trimming.
  4. Never assume 4096 for Ollama or query model 'default'.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse, urlunparse

_PIN_MARKER_RE = re.compile(r"\[PIN\]|\bPIN_[A-Z0-9_]+\b")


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
    reserved_output_tokens: int = 0
    effective_required_tokens: int | None = None
    context_limit_known: bool = False
    context_limit_source: str = "unknown"
    count_method: str = "unknown"
    estimated: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["effective_required_tokens"] is None:
            d["effective_required_tokens"] = self.prompt_tokens + max(0, self.reserved_output_tokens)
        return d


@dataclass(frozen=True)
class OllamaContextCheck:
    context_length: int | None
    is_default_4k: bool | None
    warning: str | None = None
    remediation: str | None = None
    source: str = "unknown"
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_base_url(base_url: str) -> str:
    """Normalize a backend base URL so /v1/* and /api/* routes are never double-prefixed."""
    raw = (base_url or "").strip()
    if not raw:
        return ""
    stripped = raw.rstrip("/")
    parsed = urlparse(stripped)
    path = (parsed.path or "").rstrip("/")
    if path == "/v1":
        path = ""
    elif path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, path, parsed.params, parsed.query, parsed.fragment)).rstrip("/")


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


def extract_reserved_output_tokens(payload: dict[str, Any], *, is_ollama_native: bool = False) -> int:
    """Extract requested output token reservation (max_completion_tokens / max_tokens / num_predict)."""
    if is_ollama_native:
        opts = payload.get("options")
        if isinstance(opts, dict):
            np = opts.get("num_predict")
            if isinstance(np, int) and not isinstance(np, bool) and np > 0:
                return np
        return 0
    for key in ("max_completion_tokens", "max_tokens"):
        val = payload.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return 0


def estimate_messages_tokens(
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    *,
    prompt: str | None = None,
) -> int:
    """Conservative local token estimate over serialized messages + tools (or raw prompt)."""
    total_bytes = 0
    framing = 0
    if messages:
        total_bytes += len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        framing += 4 * len(messages)
    if tools:
        total_bytes += len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if prompt:
        total_bytes += len(str(prompt).encode("utf-8"))
    if total_bytes == 0:
        return 0
    return max(1, math.ceil(total_bytes / 4) + framing)


def is_pinned_message(msg: dict[str, Any]) -> bool:
    """Return True if a message is explicitly marked pinned or carries a PIN marker."""
    if not isinstance(msg, dict):
        return False
    if msg.get("pinned") is True:
        return True
    meta = msg.get("metadata")
    if isinstance(meta, dict) and meta.get("pinned") is True:
        return True
    content = msg.get("content")
    if isinstance(content, str) and _PIN_MARKER_RE.search(content):
        return True
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str) and _PIN_MARKER_RE.search(part["text"]):
                return True
    return False


def _group_atomic_units(messages: list[dict[str, Any]]) -> list[tuple[bool, list[dict[str, Any]]]]:
    """Group messages into (preserved, msgs) units without splitting tool_call/tool pairs."""
    units: list[tuple[bool, list[dict[str, Any]]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if not isinstance(msg, dict):
            units.append((False, [msg]))
            i += 1
            continue
        role = msg.get("role")
        if role == "system":
            units.append((True, [msg]))
            i += 1
            continue
        tool_calls = msg.get("tool_calls")
        if role == "assistant" and isinstance(tool_calls, list) and len(tool_calls) > 0:
            tc_ids = {
                str(tc.get("id"))
                for tc in tool_calls
                if isinstance(tc, dict) and tc.get("id") is not None
            }
            group = [msg]
            j = i + 1
            while j < n and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
                tid = messages[j].get("tool_call_id")
                if not tc_ids or tid is None or str(tid) in tc_ids:
                    group.append(messages[j])
                    j += 1
                else:
                    break
            pinned = any(is_pinned_message(m) for m in group)
            units.append((pinned, group))
            i = j
            continue
        units.append((is_pinned_message(msg), [msg]))
        i += 1
    return units


def build_compacted_messages(
    messages: list[dict[str, Any]],
    *,
    drop_count: int,
    context_limit: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Drop the oldest `drop_count` unpinned, non-system atomic units while keeping pairs & tail intact.

    Returns (compacted_messages, dropped_message_count, preserved_pinned_count).
    Never drops the very last non-system/non-pinned unit (active user query).
    """
    units = _group_atomic_units(messages)
    droppable_indices = [idx for idx, (preserved, _grp) in enumerate(units) if not preserved]
    # Keep at least the final non-preserved unit (active prompt turn) when possible.
    if droppable_indices:
        droppable_indices = droppable_indices[:-1]

    to_drop = set(droppable_indices[: max(0, drop_count)])
    preserved_pinned_count = sum(
        1
        for preserved, grp in units
        if preserved and any(m.get("role") != "system" for m in grp if isinstance(m, dict))
    )
    dropped_msgs = sum(len(units[idx][1]) for idx in to_drop)
    if dropped_msgs == 0:
        return list(messages), 0, preserved_pinned_count

    system_head: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for idx, (_preserved, grp) in enumerate(units):
        if idx in to_drop:
            continue
        if len(grp) == 1 and isinstance(grp[0], dict) and grp[0].get("role") == "system":
            system_head.append(grp[0])
        else:
            rest.extend(grp)

    summary_msg = {
        "role": "system",
        "content": (
            f"[LeanLLM opt-in compaction: dropped {dropped_msgs} older unpinned messages "
            f"to fit {context_limit} tokens]"
        ),
    }
    return system_head + [summary_msg] + rest, dropped_msgs, preserved_pinned_count


def count_droppable_units(messages: list[dict[str, Any]]) -> int:
    """Return number of unpinned non-system atomic units eligible for opt-in compaction."""
    units = _group_atomic_units(messages)
    droppable = [idx for idx, (preserved, _grp) in enumerate(units) if not preserved]
    return max(0, len(droppable) - 1)


def evaluate_context_guard(
    prompt_tokens: int,
    context_limit: int | None,
    *,
    warn_ratio: float = 0.80,
    allow_compaction: bool = False,
    reserved_output_tokens: int = 0,
    context_limit_source: str = "unknown",
    count_method: str = "unknown",
    estimated: bool = False,
) -> ContextGuardResult:
    """Guard against silent context trimming, reserving requested max_tokens.

    - If context_limit is unknown: allow with explicit unknown/reason metadata.
    - If prompt_tokens + reserved_output_tokens > context_limit: compact (opt-in) or reject.
    - If >= warn_ratio * context_limit: allow with warning.
    """
    reserve = max(0, int(reserved_output_tokens))
    effective_required = int(prompt_tokens) + reserve
    if not context_limit or context_limit <= 0:
        return ContextGuardResult(
            ok=True,
            context_limit=None,
            prompt_tokens=prompt_tokens,
            utilization_pct=None,
            warning="Context limit unknown for active backend; cannot enforce 80% warning.",
            action="allow",
            reserved_output_tokens=reserve,
            effective_required_tokens=effective_required,
            context_limit_known=False,
            context_limit_source="unknown",
            count_method=count_method,
            estimated=estimated,
            reason="Context limit unknown for active backend",
        )
    util = round((effective_required / context_limit) * 100.0, 2)
    est_tag = " (estimated)" if estimated else ""
    if effective_required > context_limit:
        if allow_compaction:
            return ContextGuardResult(
                ok=True,
                context_limit=context_limit,
                prompt_tokens=prompt_tokens,
                utilization_pct=util,
                warning=(
                    f"Prompt ({prompt_tokens} tokens{est_tag}) + max_tokens ({reserve}) = "
                    f"{effective_required} exceeds context limit ({context_limit}); opt-in compaction triggered."
                ),
                action="compact",
                reserved_output_tokens=reserve,
                effective_required_tokens=effective_required,
                context_limit_known=True,
                context_limit_source=context_limit_source,
                count_method=count_method,
                estimated=estimated,
            )
        reserve_clause = f" + max_tokens ({reserve}) = {effective_required}" if reserve > 0 else ""
        return ContextGuardResult(
            ok=False,
            context_limit=context_limit,
            prompt_tokens=prompt_tokens,
            utilization_pct=util,
            error=(
                f"Prompt ({prompt_tokens} tokens{est_tag}){reserve_clause} exceeds backend context limit "
                f"({context_limit} tokens). Refusing silent trimming; shorten input or enable opt-in compaction."
            ),
            action="reject",
            reserved_output_tokens=reserve,
            effective_required_tokens=effective_required,
            context_limit_known=True,
            context_limit_source=context_limit_source,
            count_method=count_method,
            estimated=estimated,
        )
    if effective_required >= int(context_limit * warn_ratio):
        return ContextGuardResult(
            ok=True,
            context_limit=context_limit,
            prompt_tokens=prompt_tokens,
            utilization_pct=util,
            warning=f"Context utilization at {util:.1f}% ({effective_required}/{context_limit} tokens{est_tag}).",
            action="warn",
            reserved_output_tokens=reserve,
            effective_required_tokens=effective_required,
            context_limit_known=True,
            context_limit_source=context_limit_source,
            count_method=count_method,
            estimated=estimated,
        )
    return ContextGuardResult(
        ok=True,
        context_limit=context_limit,
        prompt_tokens=prompt_tokens,
        utilization_pct=util,
        action="allow",
        reserved_output_tokens=reserve,
        effective_required_tokens=effective_required,
        context_limit_known=True,
        context_limit_source=context_limit_source,
        count_method=count_method,
        estimated=estimated,
    )


def inspect_chat_response_reliability(
    response_json: dict[str, Any],
    *,
    incomplete_stream: bool = False,
) -> dict[str, Any]:
    """Inspect an OpenAI-compatible chat completion response for truncation and invalid tool-call JSON."""
    choices = response_json.get("choices") or []
    finish_reason = None
    truncated = False
    truncation_reason: str | None = None
    tool_calls_total = 0
    invalid_tool_calls: list[dict[str, Any]] = []

    if choices and isinstance(choices[0], dict):
        finish_reason = choices[0].get("finish_reason")
        if finish_reason == "length":
            truncated = True
            truncation_reason = "length"
        elif incomplete_stream:
            truncated = True
            truncation_reason = "incomplete_stream"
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
    elif incomplete_stream:
        truncated = True
        truncation_reason = "incomplete_stream"

    return {
        "finish_reason": finish_reason,
        "truncated": truncated,
        "truncation_reason": truncation_reason,
        "tool_calls_total": tool_calls_total,
        "invalid_tool_call_json": len(invalid_tool_calls) > 0,
        "invalid_tool_calls": invalid_tool_calls,
    }


def check_ollama_context_length(
    show_payload: dict[str, Any] | None,
    *,
    ps_context_length: int | None = None,
    source: str | None = None,
) -> OllamaContextCheck:
    """Inspect real Ollama context length from /api/ps or explicit /api/show fields.

    NEVER assumes 4096 when the value is absent.
    """
    ctx_len: int | None = None
    resolved_source = source or "unknown"

    if isinstance(ps_context_length, int) and not isinstance(ps_context_length, bool) and ps_context_length > 0:
        ctx_len = int(ps_context_length)
        resolved_source = source or "ollama_api_ps"

    payload = show_payload if isinstance(show_payload, dict) else {}
    if ctx_len is None and payload:
        params_text = str(payload.get("parameters") or "")
        for line in params_text.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].lower() == "num_ctx":
                try:
                    val = int(parts[1])
                    if val > 0:
                        ctx_len = val
                        resolved_source = "ollama_api_show"
                        break
                except ValueError:
                    pass
    if ctx_len is None and payload:
        num_ctx = payload.get("num_ctx")
        if isinstance(num_ctx, int) and not isinstance(num_ctx, bool) and num_ctx > 0:
            ctx_len = int(num_ctx)
            resolved_source = "ollama_api_show"
    if ctx_len is None and payload:
        model_info = payload.get("model_info")
        if isinstance(model_info, dict):
            for k, v in model_info.items():
                if str(k).endswith(".context_length") and isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    ctx_len = int(v)
                    resolved_source = "ollama_api_show"
                    break

    if ctx_len is None:
        return OllamaContextCheck(
            context_length=None,
            is_default_4k=None,
            warning=None,
            remediation=None,
            source="unknown",
            reason="Ollama did not report context_length; load model or check /api/ps",
        )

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
            source=resolved_source,
            reason=None,
        )
    return OllamaContextCheck(
        context_length=ctx_len,
        is_default_4k=False,
        source=resolved_source,
        reason=None,
    )


class BackendAdapter(ABC):
    """Abstract base class for all LeanLLM v0.1.0 backend adapters."""

    def __init__(self, base_url: str, *, mode: str = "attach", engine_api_key: str | None = None) -> None:
        self.base_url = normalize_base_url(base_url)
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
            "ttft_ms": MetricValue(ttft_ms, ttft_ms is not None, None if ttft_ms is not None else "No content, reasoning, or tool-call event received").to_dict(),
            "itl_ms": MetricValue(itl_ms, itl_ms is not None, None if itl_ms is not None else "Fewer than 2 content/reasoning/tool-call events").to_dict(),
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
            details = usage.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            prefill_reason = "Ollama only reports prefill/decode duration on native /api/* routes"
            decode_reason = "Ollama only reports prefill/decode duration on native /api/* routes"
            cache_reason = (
                None
                if cached is not None
                else "usage.prompt_tokens_details.cached_tokens not reported by Ollama /v1/* route"
            )

        return {
            "ttft_ms": MetricValue(ttft_ms, ttft_ms is not None, None if ttft_ms is not None else "No content, reasoning, or tool-call event received").to_dict(),
            "itl_ms": MetricValue(itl_ms, itl_ms is not None, None if itl_ms is not None else "Fewer than 2 content/reasoning/tool-call events").to_dict(),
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
            "ttft_ms": MetricValue(ttft_ms, ttft_ms is not None, None if ttft_ms is not None else "No content, reasoning, or tool-call event received").to_dict(),
            "itl_ms": MetricValue(itl_ms, itl_ms is not None, None if itl_ms is not None else "Fewer than 2 content/reasoning/tool-call events").to_dict(),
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
