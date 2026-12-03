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
uv venv --allow-existing
uv pip install --python .venv/bin/python -e ".[dev]"

if [[ "${INSTALL_GPU}" == "--gpu" ]] || command -v nvidia-smi >/dev/null 2>&1; then
  echo "==> NVIDIA GPU detected (or --gpu passed): installing PyTorch CUDA 12.8 + safetensors..."
  uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python .venv/bin/python safetensors hf-xet
fi

echo "==> Checking Node.js / npm..."
if ! command -v npm >/dev/null 2>&1; then
  echo "==> Node.js not found. Installing Node.js 22 LTS..."
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y nodejs
fi

echo "==> Installing & building LatentFlow frontend..."
cd "${ROOT_DIR}/frontend"
npm install
npm run build

echo "==> Creating workspace directories..."
mkdir -p "${ROOT_DIR}/workspace"/{datasets,models,cache,runs}

echo "==> Done! Start LatentFlow on http://localhost:8000 with:"
echo "    cd ${ROOT_DIR}/backend && .venv/bin/uvicorn latentflow.main:app --host 0.0.0.0 --port 8000"
