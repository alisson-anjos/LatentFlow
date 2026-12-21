#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_GPU="${1:-}"
export UV_LINK_MODE=copy

echo "==> Checking uv..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Installing LatentFlow backend (uv)..."
cd "${ROOT_DIR}/backend"
uv venv --python 3.12 --allow-existing
# exact, tested versions (requirements*.lock; scripts/lock_deps.sh regenerates them)
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python --no-deps -e .

if [[ "${INSTALL_GPU}" == "--gpu" ]] || command -v nvidia-smi >/dev/null 2>&1; then
  echo "==> NVIDIA GPU detected (or --gpu passed): installing PyTorch CUDA 12.8 + safetensors..."
  uv pip install --python .venv/bin/python -r requirements-gpu.lock \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
else
  echo "==> Installing CPU PyTorch for the editor and CPU workflows..."
  uv pip install --python .venv/bin/python torch==2.11.0+cpu torchvision==0.26.0+cpu safetensors \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
fi

echo "==> Checking Node.js / npm..."
if ! command -v npm >/dev/null 2>&1; then
  echo "==> Node.js not found. Installing Node.js 22 LTS..."
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y nodejs
fi

if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
  echo "Install FFmpeg (including ffprobe) for video workflows and tests. On Ubuntu: sudo apt-get install ffmpeg" >&2
fi
echo "==> Installing & building LatentFlow frontend..."
cd "${ROOT_DIR}/frontend"
npm ci
npm run build

echo "==> Creating workspace directories..."
mkdir -p "${ROOT_DIR}/workspace"/{datasets,models,cache,runs}

echo "==> Done! Start LatentFlow on http://localhost:8000 with:"
printf '    bash "%s/scripts/start.sh"\n' "$ROOT_DIR"
