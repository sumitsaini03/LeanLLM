#!/usr/bin/env bash
set -euo pipefail

# LeanLLM-6GB unified launcher (Git Bash / WSL / MSYS2)
# Starts (a) llama-server.exe (or strata) and (b) telemetry_bridge.py on 127.0.0.1:8787.
# Verified llama-server flags (build 11748 / 0.7.0-dev):
#   -fa on -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU
#   --load-mode mmap --lazy-mode on -np 1 --jinja --metrics -ctk <KV> -ctv <KV>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

ENGINE="${ENGINE:-llama_cpp}"
CTX="${CTX:-32768}"
UBATCH="${UBATCH:-1024}"
KV_TYPE="${KV_TYPE:-q8_0}"
MODEL_PATH="${MODEL_PATH:-}"
LORA_PATH="${LORA_PATH:-}"
BRIDGE_PORT="${LEANLLM_BRIDGE_PORT:-8787}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
STRATA_PORT="${STRATA_PORT:-8095}"
QAGENT_DIR="${QAGENT_DIR:-$PROJECT_DIR/../lean llm}"

# Hardware invariant: NEVER mix -ctk and -ctv types
case "$KV_TYPE" in
  f16|q8_0|q4_0) ;;
  *)
    echo "ERROR: Invalid KV_TYPE='$KV_TYPE'. Allowed matched pairs: f16, q8_0, q4_0." >&2
    exit 1
    ;;
esac

# Prefer project .venv Python when present
if [[ -x ".venv/Scripts/python.exe" ]]; then
  PY=".venv/Scripts/python.exe"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="$(command -v python || command -v python3)"
fi

# Resolve llama-server binary (project ./engine/ first, then PATH)
find_llama_server() {
  if [[ -x "$PROJECT_DIR/engine/llama-server.exe" ]]; then
    echo "$PROJECT_DIR/engine/llama-server.exe"
  elif command -v llama-server.exe >/dev/null 2>&1; then
    command -v llama-server.exe
  elif command -v llama-server >/dev/null 2>&1; then
    command -v llama-server
  else
    echo ""
  fi
}

# Resolve first .gguf shard in models/ if MODEL_PATH is not provided
find_model_gguf() {
  if [[ -n "$MODEL_PATH" ]]; then
    echo "$MODEL_PATH"
    return
  fi
  local found
  found="$(find "$PROJECT_DIR/models" -type f -name "*-00001-of-*.gguf" 2>/dev/null | head -n 1 || true)"
  if [[ -z "$found" ]]; then
    found="$(find "$PROJECT_DIR/models" -type f -name "*.gguf" ! -name "*LoRA*" ! -name "*lora*" 2>/dev/null | head -n 1 || true)"
  fi
  echo "$found"
}

ENGINE_PID=""
BRIDGE_PID=""

cleanup() {
  echo ""
  echo "Stopping LeanLLM-6GB services..."
  [[ -n "$BRIDGE_PID" ]] && kill "$BRIDGE_PID" 2>/dev/null || true
  [[ -n "$ENGINE_PID" ]] && kill "$ENGINE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [[ "$ENGINE" == "llama_cpp" ]]; then
  LLAMA_BIN="$(find_llama_server)"
  GGUF="$(find_model_gguf)"

  if [[ -z "$LLAMA_BIN" ]]; then
    echo "WARN: llama-server.exe not found in ./engine/ or PATH. Starting telemetry bridge only."
  elif [[ -z "$GGUF" || ! -f "$GGUF" ]]; then
    echo "WARN: No .gguf model found in models/ (set MODEL_PATH=D:/.../model-00001-of-00002.gguf)."
    echo "      Note: C: has limited free space; store ~35 GB AD-IQ4_XS shards on D: if available."
    echo "      Starting telemetry bridge only (dashboard will display ENGINE OFFLINE until loaded)."
  else
    LLAMA_ARGS=(
      -m "$GGUF"
      -ngl 99
      --cpu-moe
      -ot per_layer_token_embd=CPU
      --load-mode mmap
      --lazy-mode on
      -fa on
      -c "$CTX"
      -np 1
      -ub "$UBATCH"
      -ctk "$KV_TYPE"
      -ctv "$KV_TYPE"
      --jinja
      --metrics
      --host 127.0.0.1
      --port "$LLAMA_PORT"
    )
    if [[ -n "$LORA_PATH" && -f "$LORA_PATH" ]]; then
      LLAMA_ARGS+=(--lora "$LORA_PATH")
    fi
    echo "Starting llama-server: $LLAMA_BIN ${LLAMA_ARGS[*]}"
    "$LLAMA_BIN" "${LLAMA_ARGS[@]}" &
    ENGINE_PID=$!
  fi
elif [[ "$ENGINE" == "strata" ]]; then
  STRATA_BIN="$(command -v strata || true)"
  GGUF="$(find_model_gguf)"
  if [[ -z "$STRATA_BIN" ]]; then
    echo "WARN: strata binary not found on PATH. Starting telemetry bridge only."
  elif [[ -z "$GGUF" || ! -f "$GGUF" ]]; then
    echo "WARN: No .gguf model found (set MODEL_PATH=...). Starting telemetry bridge only."
  else
    echo "Starting Strata: $STRATA_BIN serve --model $GGUF --ctx $CTX --kv-type $KV_TYPE --host 127.0.0.1 --port $STRATA_PORT"
    "$STRATA_BIN" serve \
      --model "$GGUF" \
      --ple-mmap on \
      --vram-reserve-mb 1032 \
      --ctx "$CTX" \
      --kv-type "$KV_TYPE" \
      --host 127.0.0.1 \
      --port "$STRATA_PORT" &
    ENGINE_PID=$!
  fi
else
  echo "ERROR: Invalid ENGINE='$ENGINE'. Expected llama_cpp or strata." >&2
  exit 1
fi

export LEANLLM_DEFAULT_ENGINE="$ENGINE"
export LEANLLM_BRIDGE_PORT="$BRIDGE_PORT"
export LLAMA_CPP_URL="http://127.0.0.1:$LLAMA_PORT"
export STRATA_URL="http://127.0.0.1:$STRATA_PORT"
export LEANLLM_KV_TYPE="$KV_TYPE"
export LEANLLM_CTX="$CTX"

echo "Starting telemetry bridge on http://127.0.0.1:$BRIDGE_PORT ..."
"$PY" -m uvicorn server.telemetry_bridge:app --host 127.0.0.1 --port "$BRIDGE_PORT" &
BRIDGE_PID=$!

sleep 1
echo ""
echo "==================================================================="
echo "  LeanLLM-6GB Dashboard : http://127.0.0.1:$BRIDGE_PORT"
echo "  OpenAI Proxy Base URL : http://127.0.0.1:$BRIDGE_PORT/v1"
echo "  Active Engine         : $ENGINE"
echo "  Split-screen qagent command:"
echo "    cd \"$QAGENT_DIR\""
echo "    LEANLLM_API_BASE=\"http://127.0.0.1:$BRIDGE_PORT/v1\" cargo run --release -- --ctx $CTX"
echo "==================================================================="
echo "Press Ctrl+C to stop all services."

wait "$BRIDGE_PID"
