"""Setuptools build hook to bundle root dashboard assets inside `leanllm/web/`."""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

REPO_ROOT = Path(__file__).resolve().parent

REQUIRED_WEB_ASSETS = (
    "index.html",
    "app.js",
    "styles.css",
    "assets/fonts/jetbrains-mono-latin-ext.woff2",
    "assets/fonts/jetbrains-mono-latin.woff2",
    "assets/fonts/schibsted-grotesk-latin-ext.woff2",
    "assets/fonts/schibsted-grotesk-latin.woff2",
)


class _BuildPyWithAssets(_build_py):
    def run(self) -> None:
        super().run()
        web_dest_root = Path(self.build_lib) / "leanllm" / "web"
        for rel in REQUIRED_WEB_ASSETS:
            src = REPO_ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Required dashboard asset missing during wheel build: {src}")
            dst = web_dest_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        frozen_src = REPO_ROOT / "configs" / "frozen_v010.json"
        if frozen_src.is_file():
            frozen_dst = Path(self.build_lib) / "leanllm" / "data" / "frozen_v010.json"
            frozen_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(frozen_src, frozen_dst)


setup(cmdclass={"build_py": _BuildPyWithAssets})
