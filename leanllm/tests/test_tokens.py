"""Fail-first tests for D3: persisted, user-only, printed-once gateway tokens."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from leanllm import cli as cli_mod


def test_attach_and_run_persist_print_and_reuse_gateway_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    state_dir = tmp_path / "leanllm_home"
    monkeypatch.setenv("LEANLLM_HOME", str(state_dir))
    monkeypatch.delenv("LEANLLM_GATEWAY_TOKEN", raising=False)
    monkeypatch.delenv("LEANLLM_API_KEY", raising=False)

    # Dry-run must NOT persist a token or print a raw secret
    rc_dry = cli_mod.main(
        ["attach", "--backend", "ollama", "--url", "http://127.0.0.1:11434", "--port", "58881", "--dry-run"]
    )
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["base_url"] == "http://127.0.0.1:58881"
    assert dry_out["token_source"] == "would_generate"
    assert not (state_dir / "gateway.token").exists()

    # Replace uvicorn so attach runs startup banner + token creation without binding
    captured_sec = []

    class _FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            captured_sec.append(app.state.security)

    monkeypatch.setitem(__import__("sys").modules, "uvicorn", _FakeUvicorn)
    monkeypatch.setattr(cli_mod, "create_gateway_app", lambda adapter, sec, **kw: type("A", (), {"state": type("S", (), {"security": sec})()})())
    monkeypatch.setattr(cli_mod, "run_doctor", lambda **kw: {})

    rc1 = cli_mod.main(
        ["attach", "--backend", "openai", "--url", "http://127.0.0.1:59991", "--port", "58882"]
    )
    assert rc1 == 0
    out1 = capsys.readouterr().out
    tok_path = state_dir / "gateway.token"
    assert tok_path.is_file()
    tok1 = tok_path.read_text(encoding="utf-8").strip()
    assert len(tok1) >= 32
    assert "http://127.0.0.1:58882" in out1
    assert tok1 in out1
    assert captured_sec[-1].gateway_token == tok1

    if os.name != "nt":
        assert (stat.S_IMODE(tok_path.stat().st_mode) & 0o077) == 0
        assert (stat.S_IMODE(state_dir.stat().st_mode) & 0o077) == 0

    # Second run reuses persisted token
    rc2 = cli_mod.main(
        ["attach", "--backend", "openai", "--url", "http://127.0.0.1:59991", "--port", "58882"]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert tok_path.read_text(encoding="utf-8").strip() == tok1
    assert captured_sec[-1].gateway_token == tok1
    assert str(tok_path) in out2
    assert tok1 in out2

    # Env override wins without overwriting persisted file
    monkeypatch.setenv("LEANLLM_GATEWAY_TOKEN", "env-override-token-xyz")
    rc3 = cli_mod.main(
        ["attach", "--backend", "openai", "--url", "http://127.0.0.1:59991", "--port", "58882"]
    )
    assert rc3 == 0
    out3 = capsys.readouterr().out
    assert captured_sec[-1].gateway_token == "env-override-token-xyz"
    assert tok_path.read_text(encoding="utf-8").strip() == tok1
    assert "env-override-token-xyz" not in out3

    # CLI override beats env without overwriting persisted file
    rc4 = cli_mod.main(
        [
            "attach",
            "--backend",
            "openai",
            "--url",
            "http://127.0.0.1:59991",
            "--port",
            "58882",
            "--gateway-token",
            "cli-override-token-123",
        ]
    )
    assert rc4 == 0
    out4 = capsys.readouterr().out
    assert captured_sec[-1].gateway_token == "cli-override-token-123"
    assert tok_path.read_text(encoding="utf-8").strip() == tok1
    assert "cli-override-token-123" not in out4


def test_non_loopback_refuses_even_when_persisted_token_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from leanllm.tokens import resolve_gateway_token

    state_dir = tmp_path / "leanllm_home"
    monkeypatch.setenv("LEANLLM_HOME", str(state_dir))
    monkeypatch.delenv("LEANLLM_GATEWAY_TOKEN", raising=False)

    # First create a persisted token on loopback
    res = resolve_gateway_token(None, bind_host="127.0.0.1", state_dir=state_dir)
    assert res.token_source == "generated"
    assert (state_dir / "gateway.token").is_file()

    # Non-loopback without explicit CLI/env token must still refuse
    with pytest.raises(ValueError, match="Refusing non-loopback bind"):
        resolve_gateway_token(None, bind_host="0.0.0.0", state_dir=state_dir)


def test_unwritable_state_dir_fails_hard(tmp_path: Path):
    from leanllm.tokens import resolve_gateway_token

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(OSError):
        resolve_gateway_token(None, bind_host="127.0.0.1", state_dir=blocker)


def test_engine_api_key_env_not_used_as_gateway_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from leanllm.tokens import resolve_gateway_token

    state_dir = tmp_path / "leanllm_home"
    monkeypatch.setenv("LEANLLM_API_KEY", "wrong-env-var-do-not-use")
    monkeypatch.delenv("LEANLLM_GATEWAY_TOKEN", raising=False)

    res = resolve_gateway_token(None, bind_host="127.0.0.1", state_dir=state_dir)
    assert res.token != "wrong-env-var-do-not-use"
    assert res.token_source == "generated"
