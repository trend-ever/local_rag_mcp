#!/usr/bin/env bash
# One-click bootstrap script for local-rag-demo (macOS / Linux)
# Usage:
#   bash scripts/setup.sh             # Recommended: create isolated .venv with offline Chinese semantic (local_onnx) + pypdf + rjieba
#   bash scripts/setup.sh --mirror    # Same as above, using Tsinghua PyPI mirror (faster in China)
#   bash scripts/setup.sh --zero-dep  # Pure Python stdlib mode (no pip install, BM25 baseline only)

set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
ROOT_DIR="$(cd -P "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"

MODE="enhanced"
PIP_INDEX_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --zero-dep)
      MODE="zero-dep"
      ;;
    --mirror)
      PIP_INDEX_ARGS=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
      ;;
    -h|--help)
      echo "Usage: bash scripts/setup.sh [--mirror] [--zero-dep]"
      echo "  (default)   Create isolated .venv with pypdf[crypto], openpyxl, rjieba, numpy, fastembed (zero-key offline Chinese semantic)"
      echo "  --mirror    Use Tsinghua PyPI mirror for faster pip downloads in China"
      echo "  --zero-dep  Skip .venv/pip install (pure Python 3.9+ stdlib BM25 baseline)"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Please install Python 3.9+." >&2
  exit 1
fi

"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 9), f"Need Python >= 3.9, got {sys.version}"'
echo "[1/4] Python OK: $("$PYTHON_BIN" --version)"

chmod +x "${ROOT_DIR}/bin/local-rag"

if [ "$MODE" = "enhanced" ]; then
  echo "[2/4] Creating isolated virtual environment at ${ROOT_DIR}/.venv ..."
  if [ ! -x "${ROOT_DIR}/.venv/bin/python3" ]; then
    "$PYTHON_BIN" -m venv "${ROOT_DIR}/.venv"
  fi
  "${ROOT_DIR}/.venv/bin/pip" install --upgrade pip "${PIP_INDEX_ARGS[@]}" >/dev/null
  echo "[2/4] Installing permissive-license packages (pypdf[crypto], openpyxl, rjieba, numpy, fastembed)..."
  "${ROOT_DIR}/.venv/bin/pip" install "${PIP_INDEX_ARGS[@]}" \
    'pypdf[crypto]>=4.0.0' \
    'openpyxl>=3.1.0' \
    'rjieba>=0.1.0' \
    'numpy>=1.24.0' \
    'fastembed>=0.5.0'
else
  echo "[2/4] Skipping .venv install (--zero-dep pure stdlib mode)."
fi

echo "[3/4] Installing CLI command symlink to ~/.local/bin/local-rag ..."
mkdir -p "${HOME}/.local/bin"
ln -sf "${ROOT_DIR}/bin/local-rag" "${HOME}/.local/bin/local-rag"

echo "[4/4] Running smoke check..."
"${HOME}/.local/bin/local-rag" --version

echo ""
echo "============================================================"
echo "  local-rag setup completed!"
echo "============================================================"
if [[ ":${PATH}:" != *":${HOME}/.local/bin:"* ]]; then
  echo "[TIP] Add ~/.local/bin to your shell PATH:"
  echo '  export PATH="$HOME/.local/bin:$PATH"'
  echo ""
fi
echo "Next steps:"
echo "  1) One-click register MCP into your AI client (auto .bak backup):"
echo "     local-rag install antigravity"
echo "     local-rag install codex --with-skill"
echo "     local-rag install claude --with-skill"
echo "     local-rag install kimi"
echo "     local-rag install workbuddy"
echo ""
echo "  2) Index your local documents folder (auto-skips *凭据*/*credential*):"
echo "     local-rag add ~/Documents/你的文档目录"
echo "     local-rag status -p"
echo "     local-rag search \"你的问题\" -p"
echo ""
echo "  3) If downloading HuggingFace ONNX weights is slow in China, set:"
echo "     export HF_ENDPOINT=https://hf-mirror.com"
echo "============================================================"
