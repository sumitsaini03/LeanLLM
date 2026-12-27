#!/usr/bin/env bash
set -euo pipefail

# One-step, zero-sudo installer for LeanLLM on Linux / macOS.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/sumitsaini03/LeanLLM/master/install.sh | bash
#   ./install.sh --ref v0.1.1 --no-gpu
#   ./install.sh --local

REF="v0.1.1"
GPU_MODE="auto"   # auto | on | off
LOCAL_MODE=0
FORCE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref) REF="$2"; shift 2 ;;
    --gpu) GPU_MODE="on"; shift ;;
    --no-gpu) GPU_MODE="off"; shift ;;
    --local) LOCAL_MODE=1; shift ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: install.sh [--ref TAG] [--gpu|--no-gpu] [--local] [--force] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PYTHON=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
      PYTHON="$cand"
      break
    fi
  fi
done
if [[ -z "$PYTHON" ]]; then
  echo "Error: Python 3.10+ is required." >&2
  exit 1
fi
PY_VER="$("$PYTHON" -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')")"
echo "[LeanLLM] Using $PYTHON ($PY_VER)"

if [[ "$LOCAL_MODE" -eq 0 ]] && ! command -v git >/dev/null 2>&1; then
  echo "Error: git is required to install from GitHub." >&2
  exit 1
fi

USE_GPU=0
if [[ "$GPU_MODE" == "on" ]]; then
  USE_GPU=1
elif [[ "$GPU_MODE" == "auto" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  USE_GPU=1
fi

if [[ "$LOCAL_MODE" -eq 1 ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [[ "$USE_GPU" -eq 1 ]]; then
    PKG_SOURCE="${SCRIPT_DIR}[gpu]"
  else
    PKG_SOURCE="$SCRIPT_DIR"
  fi
else
  GIT_URL="git+https://github.com/sumitsaini03/LeanLLM.git@${REF}"
  if [[ "$USE_GPU" -eq 1 ]]; then
    PKG_SOURCE="leanllm[gpu] @ ${GIT_URL}"
  else
    PKG_SOURCE="$GIT_URL"
  fi
fi

if command -v pipx >/dev/null 2>&1; then
  PIPX_CMD=(pipx)
else
  echo "[LeanLLM] pipx not found; installing pipx for current user..."
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$PYTHON" -m pip install --user pipx
  fi
  PIPX_CMD=("$PYTHON" -m pipx)
fi

INSTALL_ARGS=("${PIPX_CMD[@]}" install)
if [[ "$FORCE" -eq 1 ]]; then
  INSTALL_ARGS+=(--force)
fi
INSTALL_ARGS+=("$PKG_SOURCE")

echo "[LeanLLM] Installing: $PKG_SOURCE (gpu=$USE_GPU)"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] ${INSTALL_ARGS[*]}"
  echo "[DRY-RUN] ${PIPX_CMD[*]} ensurepath"
  exit 0
fi

"${INSTALL_ARGS[@]}"
"${PIPX_CMD[@]}" ensurepath

echo ""
echo "[LeanLLM] Installation complete!"
if command -v leanllm >/dev/null 2>&1; then
  leanllm --version
elif [[ -x "$HOME/.local/bin/leanllm" ]]; then
  "$HOME/.local/bin/leanllm" --version
fi
echo ""
echo "Open a new terminal so PATH updates apply, then pick your setup:"
echo "  1) Check your machine:    leanllm doctor"
echo "  2) Attach to Ollama:      leanllm attach --backend ollama --url http://127.0.0.1:11434"
echo "  3) Attach to llama.cpp:   leanllm attach --backend llamacpp --url http://127.0.0.1:8080"
echo "  4) Attach to OpenAI/vLLM: leanllm attach --backend openai --url https://your-endpoint/v1"
echo "  5) Managed llama-server:  leanllm init  (one-time), then  leanllm run"
echo ""
echo "Dashboard URL: http://127.0.0.1:8787/"
