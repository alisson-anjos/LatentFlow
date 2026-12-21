#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../backend"
if [[ ! -x .venv/bin/uvicorn || ! -f ../frontend/dist/index.html ]]; then
  echo "Run bash scripts/install.sh from the repository root first." >&2
  exit 1
fi
exec .venv/bin/uvicorn latentflow.main:app --host 127.0.0.1 --port "${PORT:-8000}"
