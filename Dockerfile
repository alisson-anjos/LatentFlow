# Stage 1: Build React Flow Studio frontend
FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Batteries-included CUDA 12.8 GPU + FastAPI + SQLite single-port runtime (Local Docker / RunPod / Vast.ai)
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    HF_XET_HIGH_PERFORMANCE=1 \
    PORT=8000 \
    LATENTFLOW_AUTH_ENABLED=true \
    LATENTFLOW_DB_PATH=/app/workspace/latentflow.db

# the CUDA apt repository is not needed (PyTorch wheels carry CUDA) and its mirror breaks builds when out of sync
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3-pip curl git ca-certificates ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app
COPY backend/ ./backend/
COPY templates/ ./templates/
COPY custom_modules/ ./custom_modules/
COPY scripts/ ./scripts/
COPY docs/ ./docs/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN mkdir -p /app/workspace/datasets /app/workspace/models /app/workspace/cache /app/workspace/runs /app/workspace/validation_refs

WORKDIR /app/backend
RUN uv venv --python python3.12 \
    && uv pip install --no-cache --python .venv/bin/python -e ".[dev]"

# Bake the PyTorch CUDA 12.8 + safetensors + hf-xet stack by default
ARG INSTALL_GPU_STACK=true
RUN if [ "$INSTALL_GPU_STACK" = "true" ]; then \
      uv pip install --no-cache --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128 && \
      uv pip install --no-cache --python .venv/bin/python safetensors hf-xet; \
    fi && rm -rf /root/.cache

VOLUME ["/app/workspace"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["/app/backend/.venv/bin/uvicorn", "latentflow.main:app", "--host", "0.0.0.0", "--port", "8000"]
