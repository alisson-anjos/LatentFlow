#!/usr/bin/env bash
set -euo pipefail

# One-command bootstrap for RunPod / Vast.ai / Cloud GPU Pods (serves UI + API on port 8000)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8000}"
export LATENTFLOW_AUTH_ENABLED="${LATENTFLOW_AUTH_ENABLED:-true}"
export LATENTFLOW_PASSWORD="${LATENTFLOW_PASSWORD:-}"  # empty: a random one is printed in the log

echo "==> [LatentFlow Pod] Bootstrapping in ${ROOT_DIR} on port ${PORT}"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

cd "${ROOT_DIR}/backend"
if [ ! -d ".venv" ]; then
  uv venv --python 3.12
fi
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python -r requirements-gpu.lock \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-deps -e .

if command -v npm >/dev/null 2>&1; then
  cd "${ROOT_DIR}/frontend"
  npm ci
  npm run build
elif [[ ! -f "${ROOT_DIR}/frontend/dist/index.html" ]]; then
  echo "Node.js 22 and npm are required to build the Studio." >&2
  exit 1
else
  echo "Using prebuilt frontend/dist. Rebuild it after source updates." >&2
fi
command -v ffmpeg >/dev/null || echo "FFmpeg missing. Install it for video workflows." >&2

echo "==> [LatentFlow Pod] Starting single-port Studio on http://0.0.0.0:${PORT}"
cd "${ROOT_DIR}/backend"
exec .venv/bin/uvicorn latentflow.main:app --host 0.0.0.0 --port "${PORT}"
