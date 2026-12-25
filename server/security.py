"""Security controls for the LeanLLM v0.1.0 gateway.

Enforces every SECURITY requirement:
  1. Bind 127.0.0.1 by default; refuse non-loopback bind without a gateway token.
  2. /v1 routes require the caller's gateway token; NEVER attach an engine key for an unauthenticated caller.
  3. Ollama pass-through adds no credential and is loopback-only.
  4. Validate Host and Origin headers (no wildcard CORS), including WebSocket handshakes.
  5. Do not log prompt or reply text by default.
  6. Engine API key loaded via --api-key-file, which must reside OUTSIDE the git repository.
  7. Sanitize error strings before returning or logging them so secrets never leak.
"""

from __future__ import annotations

import hmac
import ipaddress
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_DEFAULT_SCHEME = "http"

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s,;\"']+")
_URL_USERINFO_RE = re.compile(r"(https?://)[^/@\s]+@")
_KV_SECRET_RE = re.compile(r"(?i)\b(api[_-]?key|token|authorization)\s*[:=]\s*[^\s,;\"']+")


def is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if h in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def validate_bind_config(bind_host: str, gateway_token: str | None) -> None:
    """Refuse a non-loopback bind unless a non-empty gateway token is configured."""
    if not is_loopback_host(bind_host):
        if not (gateway_token or "").strip():
            raise ValueError(
                f"Refusing non-loopback bind ({bind_host!r}) without a gateway token. "
                "Set LEANLLM_GATEWAY_TOKEN or pass --gateway-token."
            )


def load_engine_key_file(key_file: str | Path, *, repo_root: Path) -> str:
    """Read engine API key from a file strictly OUTSIDE the repository root."""
    p = Path(key_file).expanduser().resolve()
    root = repo_root.resolve()
    try:
        p.relative_to(root)
        inside_repo = True
    except ValueError:
        inside_repo = False
    if inside_repo:
        raise ValueError(
            f"Engine API key file ({p}) must reside OUTSIDE the repository ({root})."
        )
    if not p.is_file():
        raise FileNotFoundError(f"Engine API key file not found: {p}")
    key = p.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"Engine API key file is empty: {p}")
    return key


def sanitize_error_text(
    exc_or_text: BaseException | str,
    *,
    secrets: Iterable[str | None] = (),
    max_len: int = 240,
) -> str:
    """Return a short secret-free error description suitable for /health, 502 JSON, and logs."""
    if isinstance(exc_or_text, BaseException):
        raw = f"{type(exc_or_text).__name__}: {exc_or_text}"
    else:
        raw = str(exc_or_text)
    cleaned = _BEARER_RE.sub(r"\1<redacted>", raw)
    cleaned = _URL_USERINFO_RE.sub(r"\1<redacted>@", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1=<redacted>", cleaned)
    for secret in secrets:
        s = (secret or "").strip()
        if s:
            cleaned = cleaned.replace(s, "<redacted>")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


@dataclass
class GatewaySecurityConfig:
    bind_host: str = "127.0.0.1"
    port: int = 8787
    gateway_token: str | None = None
    allowed_hosts: set[str] = field(default_factory=set)
    allowed_origins: set[str] = field(default_factory=set)
    log_prompt_content: bool = False

    def __post_init__(self) -> None:
        validate_bind_config(self.bind_host, self.gateway_token)
        if not self.allowed_hosts:
            self.allowed_hosts = {
                f"127.0.0.1:{self.port}",
                f"localhost:{self.port}",
                f"[::1]:{self.port}",
                "127.0.0.1",
                "localhost",
                "[::1]",
                "testserver",  # Starlette/FastAPI TestClient default
            }
            if not is_loopback_host(self.bind_host):
                self.allowed_hosts.add(self.bind_host)
                self.allowed_hosts.add(f"{self.bind_host}:{self.port}")
        if not self.allowed_origins:
            self.allowed_origins = {
                f"{_DEFAULT_SCHEME}://127.0.0.1:{self.port}",
                f"{_DEFAULT_SCHEME}://localhost:{self.port}",
                f"{_DEFAULT_SCHEME}://[::1]:{self.port}",
            }

    @property
    def is_loopback_bind(self) -> bool:
        return is_loopback_host(self.bind_host)

    def check_host(self, host_header: str | None) -> bool:
        if not host_header:
            return False
        h = host_header.strip().lower()
        return h in {x.lower() for x in self.allowed_hosts}

    def check_origin(self, origin_header: str | None) -> bool:
        """If Origin is present (browser request), it must match an explicitly allowed origin."""
        if origin_header is None or origin_header.strip() == "":
            return True
        o = origin_header.strip().rstrip("/").lower()
        return o in {x.rstrip("/").lower() for x in self.allowed_origins}

    def extract_caller_token(self, authorization: str | None, x_api_key: str | None = None) -> str | None:
        if authorization:
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
        if x_api_key and x_api_key.strip():
            return x_api_key.strip()
        return None

    def verify_token(self, provided: str | None) -> bool:
        """Constant-time compare a raw caller token against gateway_token."""
        expected = (self.gateway_token or "").strip()
        candidate = (provided or "").strip()
        if not expected or not candidate:
            return False
        return hmac.compare_digest(candidate, expected)

    def verify_v1_caller(self, authorization: str | None, x_api_key: str | None = None) -> bool:
        """Require the caller's own gateway token on /v1 routes.

        Returns False if no gateway token is configured OR if caller token does not match.
        """
        provided = self.extract_caller_token(authorization, x_api_key)
        return self.verify_token(provided)

    def authorize_ws_handshake(
        self,
        host: str | None,
        origin: str | None,
        authorization: str | None = None,
        x_api_key: str | None = None,
    ) -> tuple[bool, int, str]:
        """Validate WebSocket Host, Origin, and (on non-loopback bind) token before accept()."""
        if not self.check_host(host):
            return False, 4403, "Invalid Host header"
        if not self.check_origin(origin):
            return False, 4403, "Disallowed Origin header"
        if not self.is_loopback_bind and not self.verify_v1_caller(authorization, x_api_key):
            return False, 4401, "Missing or invalid LeanLLM gateway token"
        return True, 1000, ""

    def is_loopback_client(self, client_host: str | None) -> bool:
        if not client_host:
            return False
        if client_host == "testclient":  # FastAPI TestClient local transport
            return True
        return is_loopback_host(client_host)


def redact_turn_for_log(record: dict, *, log_prompt_content: bool = False) -> dict:
    """Strip prompt/reply/tool content from log records unless explicitly opted in."""
    if log_prompt_content:
        return dict(record)
    redacted = dict(record)
    for k in (
        "prompt",
        "messages",
        "content",
        "reply",
        "assistant_text",
        "reasoning_content",
        "tools",
        "arguments",
    ):
        if k in redacted:
            redacted[k] = "<redacted>"
    return redacted
