#!/bin/sh
set -e

PY="/app/backend/.venv/bin/python"
if [ -x "$PY" ] && [ -f "/app/scripts/ensure_gpu_runtime.py" ]; then
    "$PY" /app/scripts/ensure_gpu_runtime.py || true
fi

exec "$@"
