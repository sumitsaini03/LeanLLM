"""Unified config format and hardware profiles for LeanLLM v0.1.0.

Local machine paths (model GGUF, LoRA, engine binary, key file) live in an
uncommitted local config file (configs/local.json or ~/.leanllm/local.json),
never hardcoded in tracked repo files.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_CONFIG_PATHS = (
    REPO_ROOT / "configs" / "local.json",
    Path.home() / ".leanllm" / "local.json",
)


@dataclass(frozen=True)
class EngineProfile:
    name: str
    description: str
    fit: str = "off"
    ngl: int = 99
    n_cpu_moe: int | None = None
    cpu_moe: bool = True
    tensor_override: str = "per_layer_token_embd=CPU"
    ctx_size: int = 32768
    parallel: int = 1
    ubatch_size: int = 2048
    threads: int = 4
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    cache_ram: int = 512
    ctx_checkpoints: int = 8
    checkpoint_min_step: int | None = None
    reasoning_budget: int = 256
    reasoning_budget_message: str = "Budget reached, answering now."
    reasoning_preserve: bool = False
    reasoning_format: str = "deepseek"
    temp: float = 0.35
    top_k: int = 20
    top_p: float = 0.9
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    load_mode: str = "mmap"
    lazy_mode: str = "on"
    flash_attn: str = "on"

    def to_llama_server_args(
        self,
        *,
        model_path: str,
        engine_exe: str = "llama-server",
        lora_path: str | None = None,
        api_key_file: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> list[str]:
        """Build explicit, reproducible llama-server CLI arguments."""
        args = [
            engine_exe,
            "-m", model_path,
        ]
        if lora_path:
            args.extend(["--lora", lora_path])
        args.extend([
            "--fit", self.fit,
            "-ngl", str(self.ngl),
        ])
        if self.n_cpu_moe is not None:
            args.extend(["--n-cpu-moe", str(self.n_cpu_moe)])
        elif self.cpu_moe:
            args.append("--cpu-moe")
        if self.tensor_override:
            args.extend(["-ot", self.tensor_override])
        args.extend([
            "--load-mode", self.load_mode,
            "--lazy-mode", self.lazy_mode,
            "-fa", self.flash_attn,
            "-c", str(self.ctx_size),
            "-np", str(self.parallel),
            "-ub", str(self.ubatch_size),
            "-t", str(self.threads),
            "-ctk", self.cache_type_k,
            "-ctv", self.cache_type_v,
            "-cram", str(self.cache_ram),
            "-ctxcp", str(self.ctx_checkpoints),
        ])
        if self.checkpoint_min_step is not None:
            args.extend(["-cms", str(self.checkpoint_min_step)])
        args.extend([
            "--reasoning-budget", str(self.reasoning_budget),
            "--reasoning-budget-message", self.reasoning_budget_message,
            "--reasoning-preserve" if self.reasoning_preserve else "--no-reasoning-preserve",
            "--reasoning-format", self.reasoning_format,
            "--temp", str(self.temp),
            "--top-k", str(self.top_k),
            "--top-p", str(self.top_p),
            "--min-p", str(self.min_p),
            "--repeat-penalty", str(self.repeat_penalty),
            "--jinja",
            "--metrics",
            "--host", host,
            "--port", str(port),
        ])
        if api_key_file:
            args.extend(["--api-key-file", api_key_file])
        return args

    def fingerprint(self) -> dict[str, Any]:
        return asdict(self)


PROFILES: dict[str, EngineProfile] = {
    "loq-6gb": EngineProfile(
        name="loq-6gb",
        description="Lenovo LOQ RTX 3050 6 GB VRAM + 24 GB DDR5 RAM + Ryzen 5 7235HS (4C/8T), Qwen4-35B-A3B 32K",
    ),
}


def load_local_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load uncommitted local machine config (model_path, lora_path, engine_exe, api_key_file)."""
    candidates = [Path(path)] if path else list(DEFAULT_LOCAL_CONFIG_PATHS)
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                return {}
    return {}


def get_profile(name: str) -> EngineProfile:
    key = (name or "loq-6gb").strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}. Available: {', '.join(sorted(PROFILES))}")
    return PROFILES[key]
