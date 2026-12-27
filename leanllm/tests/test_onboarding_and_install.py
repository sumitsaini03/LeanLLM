"""Tests for easy-install onboarding: local config search order, GPU fallback, leanllm init, and installers."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from leanllm import cli, config

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_local_config_checks_cwd_then_leanllm_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work_dir = tmp_path / "work"
    (work_dir / "configs").mkdir(parents=True)
    home_dir = tmp_path / "home"
    home_dir.mkdir(parents=True)
    monkeypatch.setenv("LEANLLM_HOME", str(home_dir))
    monkeypatch.chdir(work_dir)

    # 1. Falls back to LEANLLM_HOME/local.json when cwd has none.
    home_cfg = home_dir / "local.json"
    home_cfg.write_text(json.dumps({"model_path": "from-home.gguf", "temp": 0.9}), encoding="utf-8")
    loaded_home = config.load_local_config(warn_ignored=False)
    assert loaded_home["model_path"] == "from-home.gguf"
    assert "temp" not in loaded_home  # non-local tuning key strictly ignored

    # 2. cwd/configs/local.json takes precedence over LEANLLM_HOME/local.json (pipx checkout UX fix).
    cwd_cfg = work_dir / "configs" / "local.json"
    cwd_cfg.write_text(json.dumps({"model_path": "from-cwd.gguf"}), encoding="utf-8")
    loaded_cwd = config.load_local_config(warn_ignored=False)
    assert loaded_cwd["model_path"] == "from-cwd.gguf"


def test_read_gpu_vram_falls_back_to_nvidia_smi_when_pynvml_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "pynvml":
            raise ModuleNotFoundError("No module named 'pynvml'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.setattr(cli.shutil, "which", lambda cmd: "nvidia-smi" if cmd == "nvidia-smi" else None)
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="NVIDIA GeForce RTX 3050 6GB, 1200, 6144, 4944\n", stderr=""),
    )
    gpu = cli._read_gpu_vram()
    assert gpu["available"] is True
    assert gpu["source"] == "nvidia-smi"
    assert gpu["gpu_name"] == "NVIDIA GeForce RTX 3050 6GB"
    assert gpu["vram_used_mb"] == 1200.0
    assert gpu["vram_total_mb"] == 6144.0
    assert gpu["vram_free_mb"] == 4944.0

    # When both pynvml and nvidia-smi are missing, returns truthful unavailable reason (never 0).
    monkeypatch.setattr(cli.shutil, "which", lambda cmd: None)
    gpu_na = cli._read_gpu_vram()
    assert gpu_na["available"] is False
    assert "pynvml" in gpu_na["reason"]


def test_leanllm_init_writes_local_only_keys_and_guards_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_dir = tmp_path / "leanllm_home"
    key_file = tmp_path / "engine.key"
    key_file.write_text("dummy-test-key-value-outside-repo\n", encoding="utf-8")
    monkeypatch.setenv("LEANLLM_HOME", str(home_dir))

    rc = cli.main([
        "init",
        "--non-interactive",
        "--engine-exe", "llama-server",
        "--model", "model.gguf",
        "--lora", "repair.gguf",
        "--api-key-file", str(key_file),
    ])
    assert rc == 0
    out_file = home_dir / "local.json"
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert set(saved.keys()) == {"engine_exe", "model_path", "lora_path", "api_key_file"}
    assert saved["model_path"] == "model.gguf"

    # Refuses overwrite without --force in non-interactive mode.
    with pytest.raises(SystemExit):
        cli.main(["init", "--non-interactive", "--model", "other.gguf"])

    # Allows overwrite with --force.
    rc2 = cli.main(["init", "--non-interactive", "--force", "--model", "other.gguf"])
    assert rc2 == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["model_path"] == "other.gguf"


def test_leanllm_init_rejects_key_file_inside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_dir = tmp_path / "leanllm_home"
    inside_key = REPO_ROOT / "configs" / "_tmp_test_forbidden.key"
    monkeypatch.setenv("LEANLLM_HOME", str(home_dir))
    inside_key.write_text("not-allowed\n", encoding="utf-8")
    try:
        with pytest.raises(SystemExit):
            cli.main([
                "init",
                "--non-interactive",
                "--model", "model.gguf",
                "--api-key-file", str(inside_key),
            ])
    finally:
        if inside_key.exists():
            inside_key.unlink()


def test_installer_scripts_hygiene_and_dry_run() -> None:
    ps1 = (REPO_ROOT / "install.ps1").read_text(encoding="utf-8")
    sh = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
    for label, text in (("install.ps1", ps1), ("install.sh", sh)):
        assert "C:\\Users\\" not in text, f"personal path in {label}"
        assert "LEAN-LLM -6GB" not in text, f"Desktop path in {label}"
        assert "https://github.com/sumitsaini03/LeanLLM.git" in text
        assert "leanllm[gpu]" in text

    if sys.platform == "win32":
        # Verify PowerShell 5.1 syntax parse cleanly + -DryRun exits 0
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "install.ps1"), "-DryRun"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"install.ps1 -DryRun failed: {proc.stderr}\n{proc.stdout}"
        assert "[DRY-RUN]" in proc.stdout
