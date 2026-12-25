"""Package-data asset and frozen-config resolution for LeanLLM v0.1.0.

Resolves web UI assets (`index.html`, `app.js`, `styles.css`, and self-hosted
`assets/fonts/*.woff2`) from installed package data (`importlib.resources`) first,
falling back to the repository root only in source/editable checkouts.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

WEB_ASSET_FILES: tuple[str, ...] = (
    "index.html",
    "app.js",
    "styles.css",
    "assets/fonts/jetbrains-mono-latin-ext.woff2",
    "assets/fonts/jetbrains-mono-latin.woff2",
    "assets/fonts/schibsted-grotesk-latin-ext.woff2",
    "assets/fonts/schibsted-grotesk-latin.woff2",
)

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".woff2": "font/woff2",
    ".json": "application/json; charset=utf-8",
}


def _validate_rel_path(rel_path: str) -> tuple[str, ...]:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or ":" in rel_path:
        raise ValueError(f"Invalid asset path: {rel_path!r}")
    if rel_path.startswith("/"):
        raise ValueError(f"Asset path must be relative: {rel_path!r}")
    parts = rel_path.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Unsafe asset path segment in {rel_path!r}")
    return tuple(parts)


def get_asset_media_type(rel_path: str) -> str:
    suffix = Path(rel_path).suffix.lower()
    return _MIME_TYPES.get(suffix, "application/octet-stream")


def _is_source_checkout() -> bool:
    return (REPO_ROOT / "pyproject.toml").is_file()


def read_web_asset(rel_path: str) -> tuple[bytes, str]:
    """Read a packaged dashboard asset and return `(bytes, media_type)`.

    Raises:
        ValueError: if `rel_path` contains traversal, backslashes, or absolute prefixes.
        FileNotFoundError: if the asset is not found in package data or editable checkout.
    """
    parts = _validate_rel_path(rel_path)
    media_type = get_asset_media_type("/".join(parts))

    # 1. Installed wheel / pipx package data
    try:
        node = resources.files("leanllm").joinpath("web", *parts)
        if node.is_file():
            return node.read_bytes(), media_type
    except (FileNotFoundError, ModuleNotFoundError, NotADirectoryError):
        pass

    # 2. Editable / source checkout fallback
    if _is_source_checkout():
        root_resolved = REPO_ROOT.resolve()
        candidate = (REPO_ROOT.joinpath(*parts)).resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Asset path escapes repository root: {rel_path!r}") from exc
        if candidate.is_file():
            return candidate.read_bytes(), media_type

    raise FileNotFoundError(f"Web asset not found: {rel_path!r}")


def resolve_frozen_config_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve `frozen_v010.json` path (explicit -> repo configs/ -> package data)."""
    if explicit_path is not None:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Frozen config file not found: {p}")
        return p

    if _is_source_checkout():
        repo_cfg = (REPO_ROOT / "configs" / "frozen_v010.json").resolve()
        if repo_cfg.is_file():
            return repo_cfg

    try:
        node = resources.files("leanllm").joinpath("data", "frozen_v010.json")
        if node.is_file():
            candidate = Path(str(node))
            if candidate.is_file():
                return candidate
    except (FileNotFoundError, ModuleNotFoundError, NotADirectoryError):
        pass

    raise FileNotFoundError("No frozen_v010.json found in configs/ or package data.")
