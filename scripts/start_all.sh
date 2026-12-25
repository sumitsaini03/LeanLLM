#!/usr/bin/env bash
set -euo pipefail

# LeanLLM unified launcher (Git Bash / WSL / MSYS2)
# Starts the LeanLLM gateway + supervised llama-server via `leanllm run`.
# The gateway is the ONLY product HTTP/WebSocket server.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

GATEWAY_PORT="${LEANLLM_GATEWAY_PORT:-8787}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
MODEL_PATH="${MODEL_PATH:-}"
LORA_PATH="${LORA_PATH:-}"
API_KEY_FILE="${LEANLLM_ENGINE_KEY_FILE:-}"

# Prefer project .venv Python when present
if [[ -x ".venv/Scripts/python.exe" ]]; then
  PY=".venv/Scripts/python.exe"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="$(command -v python || command -v python3)"
fi

ARGS=(-m leanllm.cli run --host 127.0.0.1 --port "$GATEWAY_PORT" --engine-port "$LLAMA_PORT")
if [[ -n "$MODEL_PATH" ]]; then
  ARGS+=(--model "$MODEL_PATH")
fi
if [[ -n "$LORA_PATH" ]]; then
  ARGS+=(--lora "$LORA_PATH")
fi
if [[ -n "$API_KEY_FILE" ]]; then
  ARGS+=(--api-key-file "$API_KEY_FILE")
fi

echo "Starting LeanLLM gateway on http://127.0.0.1:$GATEWAY_PORT ..."
exec "$PY" "${ARGS[@]}"
