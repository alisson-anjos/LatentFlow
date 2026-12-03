# LatentFlow System Architecture

## 1. High-Level Data Flow
```
React Flow Studio (frontend/dist)
   │  REST (/api/*) + Auto-Reconnecting WebSocket (/ws/telemetry)
   ▼
FastAPI Server (backend/latentflow/main.py)
   ├── Optional Auth Middleware (LATENTFLOW_AUTH_ENABLED + LATENTFLOW_PASSWORD)
   ├── Pre-Flight Validator (GraphCompiler + node_validator disk/HF/AST checks)
   ├── SQLite WAL Database (workspace/latentflow.db)
   │      ├── runs          (status, step, loss, graph_json, logs_json, samples_json, target_image, per_node_json)
   │      ├── run_metrics   (per-step loss, grad_norm, lr, psnr, vram_mb, step_ms, loss_breakdown_json)
   │      ├── workspaces    (synced multi-tab canvases)
   │      └── app_config    (integrations, models_dir, persisted dataset loop cursors)
   └── TrainingManager (backend/latentflow/engine/runner.py)
          ├── Concurrent per-tab RunSessions (tab_id -> asyncio.Task)
          ├── Sequential FIFO Chained Queue (/api/queue/enqueue -> _drain_queue)
          ├── Dataset Stream & Forge (dataset_stream.py + dataset_forge.py)
          └── Native PyTorch training (training/trainer.py with one backend per model family in training/backends/)
```

### Lazy data side
Dataset files are never copied by graph nodes: an `Item` carries its caption, guides, image operations, trim,
augmentation and bucket, and pixels are produced when it is rendered. Training runs the data nodes through the same
executors as "Run Up To", so the preview is what is trained on.

## 2. Key REST & WebSocket Endpoints
- `/api/dataset/image | media | artifact` — stills, playable media and metadata of dataset files (`api/dataset_media.py`)
- `/api/node-history` (GET, `/export`, DELETE) — per node metrics of past runs (`api/node_history.py`)
| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Public health check + `auth_enabled` flag |
| `GET /api/auth/status`, `POST /api/auth/login` | Optional password/token authentication (sets HttpOnly `lf_token` cookie + returns Bearer token) |
| `GET /api/nodes`, `GET /api/models`, `GET /api/architectures` | Dynamic node catalog, model adapters, and tensor architecture contracts |
| `GET /api/templates` | Loads all validated JSON templates from `templates/` |
| `POST /api/node/validate` | Real disk/zip/HF/GDrive/AST/CUDA validation for a single node |
| `POST /api/graph/validate` | DAG validation, port-type matching, cycle detection, and cross-node tensor contract checks |
| `POST /api/datasets/upload` | Browser `.zip`/media upload with path-traversal protection into `workspace/datasets/` |
| `GET /api/dataset/cursor/{node_id}`, `POST /api/dataset/reset-cursor/{node_id}` | Inspect & reset SQLite-persisted dataset iteration cursor |
| `POST /api/train/start`, `POST /api/train/stop` | Pre-flight validate & run full graph or `slice_upstream(target_node_id)` |
| `GET /api/queue`, `POST /api/queue/enqueue`, `DELETE /api/queue/{job_id}` | Chained pipeline execution queue |
| `GET /api/runs`, `GET /api/runs/history`, `GET /api/runs/{run_id}`, `DELETE /api/runs/{run_id}` | Live active runs + full SQLite run history (including graph, samples, per-node outputs, metrics, logs) |
| `GET /api/workspaces`, `PUT /api/workspaces` | Persistent multi-tab canvas sync in SQLite |
| `GET /api/db/info` | Local SQLite DB path, size (KB), and row counts |
| `WS /ws/telemetry` | Streams `run_started`, `node_pulse`, `step_metrics`, `sample_preview`, `target_preview`, `log`, `queue_updated`, `run_completed/stopped/error` |

## 3. Execution Step Resolution Rules
1. If `trainer_engine` is in the compiled graph → `max_steps = trainer_engine.params.max_steps`.
2. Else if `dataset_loader` is present → `max_steps = ceil(len(selected_files) / batch_size)` according to `iteration_mode` (`first_n`, `last_n`, `all_once`, `range_slice`, `random_n`, `fixed_count`, `continuous_loop`).
3. Else (pure test/inference graph) → `max_steps = 1`.
