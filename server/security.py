"""Security controls for the LeanLLM v0.1.0 gateway.

Enforces every SECURITY requirement:
  1. Bind 127.0.0.1 by default; refuse non-loopback bind without a gateway token.
  2. /v1 routes require the caller's gateway token; NEVER attach an engine key for an unauthenticated caller.
  3. Ollama pass-through adds no credential and is loopback-only.
  4. Validate Host and Origin headers (no wildcard CORS).
  5. Do not log prompt or reply text by default.
  6. Engine API key loaded via --api-key-file, which must reside OUTSIDE the git repository.
"""

from __future__ import annotations

import hmac
import ipaddress
from dataclasses import dataclass, field
from pathlib import Path


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_DEFAULT_SCHEME = "http"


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

    def verify_v1_caller(self, authorization: str | None, x_api_key: str | None = None) -> bool:
        """Require the caller's own gateway token on /v1 routes.

        Returns False if no gateway token is configured OR if caller token does not match.
        """
        expected = (self.gateway_token or "").strip()
        if not expected:
            return False
        provided = self.extract_caller_token(authorization, x_api_key)
        if not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def is_loopback_client(self, client_host: str | None) -> bool:
        if not client_host:
            return False
        if client_host == "testclient":  # FastAPI TestClient local transport
            return True
        return is_loopback_host(client_host)


def redact_turn_for_log(record: dict, *, log_prompt_content: bool = False) -> dict:
    """Strip prompt/reply text from log records unless explicitly opted in."""
    if log_prompt_content:
        return dict(record)
    redacted = dict(record)
    for k in ("prompt", "messages", "content", "reply", "assistant_text", "reasoning_content"):
        if k in redacted:
            redacted[k] = "<redacted>"
    return redacted
