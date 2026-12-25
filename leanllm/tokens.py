"""Gateway caller token generation, user-only persistence, and precedence (D3)."""

from __future__ import annotations

import csv
import io
import os
import secrets
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from server.security import validate_bind_config

DEFAULT_TOKEN_FILENAME = "gateway.token"
_WINDOWS_BROAD_PRINCIPALS = (
    "everyone",
    "builtin\\users",
    "authenticated users",
    "nt authority\\authenticated users",
)


@dataclass(frozen=True)
class TokenResolution:
    token: str
    token_source: str  # "cli" | "env" | "persisted" | "generated" | "would_generate"
    token_file: Path | None
    token_created: bool


def resolve_state_dir(state_dir: str | Path | None = None) -> Path:
    """Return the LeanLLM state directory (`LEANLLM_HOME` or `~/.leanllm`)."""
    if state_dir is not None:
        return Path(state_dir).expanduser()
    env_home = os.environ.get("LEANLLM_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".leanllm"


def get_token_file_path(state_dir: str | Path | None = None) -> Path:
    return resolve_state_dir(state_dir) / DEFAULT_TOKEN_FILENAME


def _current_windows_sid() -> str:
    proc = subprocess.run(
        ["whoami", "/user", "/fo", "csv", "/nh"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise PermissionError(f"Failed to determine current Windows user SID: {proc.stderr.strip()}")
    rows = list(csv.reader(io.StringIO(proc.stdout.strip())))
    if not rows or len(rows[0]) < 2 or not rows[0][1].strip().startswith("S-1-"):
        raise PermissionError("Unexpected output from 'whoami /user /fo csv /nh'.")
    return rows[0][1].strip()


def harden_permissions(path: Path, *, is_dir: bool = False) -> None:
    """Restrict file or directory permissions strictly to the current user."""
    if os.name == "nt":
        sid = _current_windows_sid()
        grant = f"*{sid}:(OI)(CI)(F)" if is_dir else f"*{sid}:(F)"
        proc = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", grant],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise PermissionError(
                f"Failed to restrict Windows ACL on {path}: {(proc.stderr or proc.stdout).strip()}"
            )
    else:
        os.chmod(path, 0o700 if is_dir else 0o600)


def verify_permissions(path: Path, *, is_dir: bool = False) -> None:
    """Verify `path` is not readable/writable by other users."""
    if os.name == "nt":
        proc = subprocess.run(
            ["icacls", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise PermissionError(f"Failed to inspect Windows ACL on {path}.")
        lowered = proc.stdout.lower()
        for principal in _WINDOWS_BROAD_PRINCIPALS:
            if principal in lowered:
                raise PermissionError(
                    f"Insecure ACL on {path}: grants access to {principal!r}. "
                    "Restrict permissions to current user only."
                )
    else:
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            expected = "700" if is_dir else "600"
            raise PermissionError(
                f"Insecure permissions ({oct(mode)}) on {path}. Run: chmod {expected} \"{path}\""
            )


def _write_token_atomic(state_dir: Path, token_path: Path, token: str) -> None:
    if state_dir.exists() and not state_dir.is_dir():
        raise NotADirectoryError(f"LeanLLM state path is not a directory: {state_dir}")
    state_dir.mkdir(parents=True, exist_ok=True)
    harden_permissions(state_dir, is_dir=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".gateway.token.", dir=str(state_dir))
    tmp_path = Path(tmp_name)
    try:
        if os.name != "nt":
            os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        harden_permissions(tmp_path, is_dir=False)
        os.replace(tmp_path, token_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    verify_permissions(token_path, is_dir=False)


def resolve_gateway_token(
    cli_token: str | None,
    *,
    bind_host: str,
    state_dir: str | Path | None = None,
    dry_run: bool = False,
) -> TokenResolution:
    """Resolve the gateway caller token with strict precedence and persistence.

    Precedence:
      1. Non-loopback check FIRST: requires explicit CLI flag or `LEANLLM_GATEWAY_TOKEN`.
      2. `--gateway-token` (ephemeral, does not overwrite persisted file).
      3. `LEANLLM_GATEWAY_TOKEN` env var (ephemeral, does not overwrite persisted file).
      4. Existing `<state_dir>/gateway.token` (reused after permission verification).
      5. CSPRNG `secrets.token_urlsafe(32)` persisted atomically with user-only permissions.
    """
    cli_clean = (cli_token or "").strip()
    env_clean = os.environ.get("LEANLLM_GATEWAY_TOKEN", "").strip()
    explicit = cli_clean or env_clean
    explicit_source = "cli" if cli_clean else ("env" if env_clean else None)

    # Non-loopback binds MUST carry an explicit token before reusing or creating a file.
    validate_bind_config(bind_host, explicit or None)

    if explicit and explicit_source is not None:
        return TokenResolution(
            token=explicit,
            token_source=explicit_source,
            token_file=None,
            token_created=False,
        )

    sdir = resolve_state_dir(state_dir)
    if sdir.exists() and not sdir.is_dir():
        raise NotADirectoryError(f"LeanLLM state path is not a directory: {sdir}")
    tok_path = sdir / DEFAULT_TOKEN_FILENAME

    if tok_path.is_file():
        verify_permissions(tok_path, is_dir=False)
        existing = tok_path.read_text(encoding="utf-8").strip()
        if existing:
            return TokenResolution(
                token=existing,
                token_source="persisted",
                token_file=tok_path,
                token_created=False,
            )

    if dry_run:
        return TokenResolution(
            token="",
            token_source="would_generate",
            token_file=tok_path,
            token_created=False,
        )

    new_token = secrets.token_urlsafe(32)
    _write_token_atomic(sdir, tok_path, new_token)
    return TokenResolution(
        token=new_token,
        token_source="generated",
        token_file=tok_path,
        token_created=True,
    )


def format_startup_banner(
    *,
    base_url: str,
    resolution: TokenResolution,
    quiet: bool = False,
) -> str:
    """Format the one-time startup banner printed by `leanllm run` and `leanllm attach`."""
    lines = [f"Base URL: {base_url}"]
    if resolution.token_source == "generated":
        # Always print a newly generated token once so it is never silently invented.
        lines.append(f"Gateway token (generated): {resolution.token}")
        lines.append(f"Token file: {resolution.token_file}")
    elif resolution.token_source == "persisted":
        lines.append(f"Token file: {resolution.token_file}")
        if not quiet:
            lines.append(f"Gateway token (persisted): {resolution.token}")
    else:
        lines.append(f"Gateway token ({resolution.token_source}): provided via {resolution.token_source}")
    return "\n".join(lines)
