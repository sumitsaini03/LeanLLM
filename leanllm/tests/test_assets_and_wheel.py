"""Fail-first tests for D2: wheel package-data and outside-repo asset resolution."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_WHEEL_ENTRIES = (
    "leanllm/web/index.html",
    "leanllm/web/app.js",
    "leanllm/web/styles.css",
    "leanllm/web/assets/fonts/jetbrains-mono-latin-ext.woff2",
    "leanllm/web/assets/fonts/jetbrains-mono-latin.woff2",
    "leanllm/web/assets/fonts/schibsted-grotesk-latin-ext.woff2",
    "leanllm/web/assets/fonts/schibsted-grotesk-latin.woff2",
)


def _build_wheel(out_dir: Path) -> Path:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            str(REPO_ROOT),
            "-w",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"wheel build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    wheels = list(out_dir.glob("leanllm-*.whl"))
    assert len(wheels) == 1, f"expected 1 wheel in {out_dir}, got {wheels}"
    return wheels[0]


def test_wheel_ships_dashboard_assets_and_fonts(tmp_path: Path):
    wheel_path = _build_wheel(tmp_path / "dist")
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = set(zf.namelist())
        for entry in REQUIRED_WHEEL_ENTRIES:
            assert entry in names, f"missing wheel entry: {entry}"
        index_html = zf.read("leanllm/web/index.html").decode("utf-8")
        # Must ship the self-hosted bento dashboard, NOT legacy CDN cockpit
        assert "cdn.tailwindcss.com" not in index_html
        assert "fonts.googleapis.com" not in index_html


def test_read_web_asset_from_wheel_outside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wheel_path = _build_wheel(tmp_path / "dist")
    extract_dir = tmp_path / "site"
    with zipfile.ZipFile(wheel_path, "r") as zf:
        zf.extractall(extract_dir)

    outside_cwd = tmp_path / "outside"
    outside_cwd.mkdir()
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(extract_dir)!r}); "
        "import leanllm.assets as la; "
        "assert 'leanllm' in la.__file__; "
        "html, ct = la.read_web_asset('index.html'); "
        "assert len(html) > 100 and 'text/html' in ct and b'cdn.tailwindcss.com' not in html; "
        "js, ct_js = la.read_web_asset('app.js'); "
        "assert len(js) > 100 and 'javascript' in ct_js; "
        "css, ct_css = la.read_web_asset('styles.css'); "
        "assert len(css) > 100 and 'text/css' in ct_css; "
        "font, ct_f = la.read_web_asset('assets/fonts/jetbrains-mono-latin.woff2'); "
        "assert len(font) > 100 and ct_f == 'font/woff2'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=str(outside_cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"outside-repo import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_read_web_asset_blocks_path_traversal():
    from leanllm.assets import read_web_asset

    for bad in ("../README.md", "assets/fonts/../../README.md", "/etc/passwd", r"assets\fonts\x.woff2"):
        with pytest.raises((ValueError, PermissionError)):
            read_web_asset(bad)


def test_resolve_frozen_config_path_explicit_must_exist(tmp_path: Path):
    from leanllm.assets import resolve_frozen_config_path

    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        resolve_frozen_config_path(missing)

    present = tmp_path / "frozen.json"
    present.write_text("{}", encoding="utf-8")
    assert resolve_frozen_config_path(present) == present
