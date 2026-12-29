#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -n "${PYTHON_BIN:-}" ]; then
  PY="${PYTHON_BIN}"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PY="${REPO_DIR}/.venv/bin/python"
else
  PY="python3"
fi

echo "[env-setup] Checking ffmpeg & Japanese fonts (including NotoSansCJK-Black)..."
if ! command -v ffmpeg >/dev/null 2>&1 \
  || ! command -v fc-list >/dev/null 2>&1 \
  || ! fc-list :lang=ja | grep -qi "noto" \
  || [ ! -f /usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc ]; then
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq ffmpeg fonts-noto-cjk fonts-noto-cjk-extra
  else
    echo "[env-setup] Note: apt-get not found. Please install ffmpeg and Noto Sans CJK fonts manually (e.g., 'brew install ffmpeg' on macOS)."
  fi
fi

if [ -f "${REPO_DIR}/requirements.txt" ]; then
  echo "[env-setup] Ensuring Python dependencies via ${PY}..."
  "${PY}" -m pip install --no-input --quiet -r "${REPO_DIR}/requirements.txt"
fi

echo "[env-setup] Done."
