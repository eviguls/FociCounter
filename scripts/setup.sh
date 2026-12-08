#!/usr/bin/env bash
# FociCounter setup for macOS (Apple silicon) and Linux. Safe to run again.
# Usage (Claude runs this for you): bash setup.sh <plugin folder> <data folder>
set -euo pipefail
PLUGIN_ROOT="$1"
DATA_DIR="$2"
echo "== FociCounter setup ($(uname -s)) =="
mkdir -p "$DATA_DIR"

# 1. uv: one small program that downloads Python and all packages into a private folder.
if command -v uv >/dev/null 2>&1; then
  UV="$(command -v uv)"; echo "[1/3] uv already installed: $UV"
else
  echo "[1/3] Installing uv (Python package manager, ~30 MB)..."
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  UV="$HOME/.local/bin/uv"
fi

# 2. Python 3.11 + the exact package versions in uv.lock, into <data folder>/venv.
echo "[2/3] Installing Python 3.11 and FociCounter's packages (first time ~2 GB, 5-15 min)..."
UV_PROJECT_ENVIRONMENT="$DATA_DIR/venv" "$UV" sync --project "$PLUGIN_ROOT" --frozen --no-dev --no-editable --python 3.11

# 3. Check everything works and pre-download the Cellpose and Spotiflow models.
echo "[3/3] Checking the installation and downloading the AI models..."
"$DATA_DIR/venv/bin/focicounter" doctor --models --workdir "$DATA_DIR"
echo "SETUP COMPLETE. FociCounter command: $DATA_DIR/venv/bin/focicounter"
