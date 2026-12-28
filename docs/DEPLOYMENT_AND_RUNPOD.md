# Deployment, Docker CI, Auth, RunPod & Vast.ai Guide

> Back to [Documentation Index](./INDEX.md)

---

## 1. Local Installation

Run these commands from the repository root with Node.js 22 and Git. Install FFmpeg and ffprobe on PATH for video processing and tests. See [optional dependencies](ADVANCED_WORKFLOWS.md). Local start scripts use loopback and PORT (default 8000). Use `bash scripts/start_pod.sh` for an authenticated cloud deployment. It rebuilds the frontend when npm is present.

### Linux / WSL2 (CUDA 12.8)
```bash
bash scripts/install.sh
bash scripts/start.sh
```

### Windows (PowerShell + CUDA 12.8)
```powershell
.\scripts\install.ps1
.\scripts\start.ps1
```

The GPU lock pins CUDA 12.8 torch and torchvision builds. Keep both pinned when adding extras.

---

## Hugging Face access
Models are downloaded on first use. For gated repositories accept the license on the model page and give the
studio a token (Settings > Integrations, `HF_TOKEN`, or `hf auth login`). Point `HF_HOME` at a large
volume: FLUX.2 9B needs about 35 GB, Qwen-Image 2.1 about 33 GB.

## Model locations (folders you already have)
A model location is a folder on the server that already holds models: a ComfyUI `models` folder, a Stable
Diffusion WebUI / Forge / reForge `models` folder, a SwarmUI `Models` folder, a Hugging Face cache (`.../hub`) or any
other folder. Add them in **Settings > Model locations**, by typing the full path or with **Detect**, which looks
only at the usual install folders and at `HF_HUB_CACHE` / `HF_HOME`. Each location then shows as a shortcut in the
file picker and the file manager, where its files can be browsed, previewed and inspected, and a node setting can
point at one of them. A file picked there is stored as its absolute path, which training reads as it is.

- **Read-only.** Nothing is copied, linked or moved. The Studio never writes, renames, deletes, uploads into or
  downloads from a location; settings that are written to (output folders and files) cannot be picked there.
- **Refused folders:** a drive or filesystem root (`/mnt/<letter>` on WSL), your home folder and any folder that
  contains it, system folders and folders that contain one, hidden folders in your home (except the Hugging Face
  cache), the workspace, LatentFlow's own folder and any folder that contains the workspace, the database or the
  code. Hidden files and folders inside a location are not shown or read. The reason is shown when a folder is
  refused.
- **Stored** in the SQLite `app_config` table (key `model_locations`).
- **Operator control** (pods, shared servers):
  - `LATENTFLOW_MODEL_LOCATIONS`: paths separated by `:` (`;` on Windows). They are always present, shown as set by
    the server, and cannot be removed from the UI.
  - `LATENTFLOW_MODEL_LOCATIONS_LOCKED=true`: the list cannot be changed through the UI or the API; only the
    `LATENTFLOW_MODEL_LOCATIONS` folders apply.
- **Docker:** the folder must be mounted into the container (for example `-v /data/ComfyUI/models:/models/comfyui:ro`)
  and added by its path inside the container.

### Browsing the rest of the machine

The folder picker and the file manager can open any other folder of the server, read-only, so a dataset can be
used where it is. System folders, hidden folders and LatentFlow's own folder are refused; outside the workspace only
media and `.txt` / `.caption` files can be opened, and nothing can be written there.
`LATENTFLOW_BROWSE_COMPUTER=false` turns it off; it is off by default when `LATENTFLOW_MODEL_LOCATIONS_LOCKED=true`
(set `LATENTFLOW_BROWSE_COMPUTER=true` to keep it on there).
- **Windows:** no symlinks or junctions are created, so no special privilege is needed. Drive letters and network
  shares (`\\server\share\models`) work, but files on a network share load as slowly as the network allows.

### Model files: use a file you have instead of a download
Under the locations, **Model files** lists the files the built-in model families download (transformer, text
encoder, VAE, training adapter) and the local file used in place of each. It is a view of
`workspace/local_files.json` (or the file named by `LATENTFLOW_LOCAL_FILES`), which a model set to download
automatically already reads.

- **Find matches** looks in the model folders of your locations (`diffusion_models`, `text_encoders`, `vae`,
  `loras` and the A1111 equivalents; the Hugging Face cache is left out because downloads already use it) for
  `.safetensors` files that fit, and offers them per file.
- **Auto-map** takes the best match for every file that has no usable entry yet. Entries that already point at a
  file are kept.
- **Choose file** picks any `.safetensors` file inside a model location or the workspace.
- **Download** fetches a file that is neither mapped nor in the Hugging Face cache yet, the same way a model does
  when it first loads. It runs in the background with its progress shown, cannot be stopped, and reports why it
  failed (a restricted repository, no disk space). A file already in the cache shows as **Downloaded**.
- A mapped file that no longer exists is shown as **File missing**; remove the entry or choose another file, since a
  model whose mapped file is missing does not load.
- Entries written by hand for other repositories are listed under **Other entries** and are never changed.
- With `LATENTFLOW_MODEL_LOCATIONS_LOCKED=true` the list is read-only.

`huggingface.models_dir` and `LATENTFLOW_MODELS_DIR` keep working as before.

## 2. Optional Password Authentication
```bash
export LATENTFLOW_AUTH_ENABLED=true
export LATENTFLOW_PASSWORD="your-strong-password"
```
- `GET /api/health` remains public (`{"status":"ok", ..., "auth_enabled": true}`).
- `POST /api/auth/login` sets an HttpOnly session cookie and returns a Bearer token.
- Leave `LATENTFLOW_PASSWORD` unset (or empty) and the Studio prints a one-time password at startup and uses that one. Only whoever started the pod knows it.

---

## 3. SQLite Persistence
- Default DB path: `workspace/latentflow.db` (WAL mode, auto-created & auto-migrated on startup).
- Override via `LATENTFLOW_DB_PATH=/path/to/db.sqlite` (used by `pytest` in `backend/tests/conftest.py`).
- `recover_interrupted_runs()` runs **once at server startup** in `main.py` — never on `enqueue()`.

---

## 4. Docker & GitHub Actions CI (Keep Latest 3 Images)
The documentation site deploys only when the repository variable `PAGES_ENABLED` is `true` (after enabling GitHub Pages with the GitHub Actions source), or when the workflow is started by hand.

The repository includes a batteries-included CUDA 12.8 [`Dockerfile`](../Dockerfile) (Node 22 frontend build + Python 3.12 + PyTorch `cu128` + `safetensors`, `hf-xet`) and a GitHub Actions workflow [`.github/workflows/docker-publish.yml`](../.github/workflows/docker-publish.yml) that:
1. Builds and pushes an image when a version tag such as `v1.2.0` is pushed (tags: the version, `latest` and `sha-<short>`), or when started by hand (`sha-<short>` only). Pushes to `main` build nothing.
2. Runs `actions/delete-package-versions@v5` with `min-versions-to-keep: 3` to automatically prune older GHCR container versions while keeping the 3 most recent builds.

### Pinned dependencies and the test workflows
The image, `scripts/install.sh`, `scripts/install.ps1` and `scripts/start_pod.sh` install exact versions from `backend/requirements.lock` and `backend/requirements-gpu.lock` (PyTorch `2.11.0+cu128`), so a new release of a package reaches nobody before the tests have run with it. `pyproject.toml` keeps the allowed ranges; `scripts/lock_deps.sh` turns them into the lock files, and `scripts/lock_deps.sh --upgrade` moves every package to its newest allowed version.

- **Tests** ([`.github/workflows/tests.yml`](../.github/workflows/tests.yml)), on every push to `main`, every pull request, every day and before each image build (the image is published only when it passes):
  - *Locked versions*: checks that the lock files match `pyproject.toml`, installs them (PyTorch on CPU) and runs the backend tests, starting with `tests/test_dependency_api.py`, which exercises every package the Studio uses (tokenizers, safetensors, PyAV, Pillow, pyarrow, huggingface_hub, FastAPI, PyTorch) through the Studio's own code.
  - *Newest allowed versions* (canary, allowed to fail): the same tests with the newest releases `pyproject.toml` allows. When it turns red, a package's next release breaks something: fix the code, or cap the package in `pyproject.toml` (as `tokenizers<1`).
- **Dependency update** ([`.github/workflows/deps-update.yml`](../.github/workflows/deps-update.yml)), every Monday: upgrades the locks, runs the tests and opens a pull request when something changed and the tests pass. It needs *Allow GitHub Actions to create and approve pull requests* under Settings → Actions → General.

Tests that already fail on `main` for reasons of their own are listed in `backend/tests/known_failures.txt`; CI skips them until they are fixed.

Local Docker run:
```bash
docker build -t latentflow:latest .
docker run --gpus all -p 8000:8000 \
  -e LATENTFLOW_AUTH_ENABLED=true \
  -e LATENTFLOW_PASSWORD=choose-a-strong-password \
  -v $(pwd)/workspace:/app/workspace \
  latentflow:latest
```

---

## 5. RunPod & Vast.ai Cloud GPU Deployment
For Vast.ai, you can use the maintainer's [referral link](https://cloud.vast.ai/?ref_id=142589) to open the GPU marketplace.

Both **RunPod** and **Vast.ai** use the exact same Docker image (`ghcr.io/<OWNER>/latentflow:latest`):
1. **Image:** `ghcr.io/<OWNER>/latentflow:latest`
2. **Exposed HTTP Port:** `8000`
3. **Persistent Volume:** `/app/workspace` (100 GB+ recommended)
4. **Env Vars:** `LATENTFLOW_AUTH_ENABLED=true`, `LATENTFLOW_PASSWORD=...`, optional `HF_TOKEN=...`
5. **Fast checkpoint download** (`HF_XET_HIGH_PERFORMANCE=1` is pre-enabled in the Docker image):
   ```bash
   HF_XET_HIGH_PERFORMANCE=1 /app/backend/.venv/bin/python -c \
     'from huggingface_hub import hf_hub_download; hf_hub_download("Comfy-Org/MiniMax-H3-Image", "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", local_dir="/app/workspace/models")'
   ```
6. **VRAM Guidelines for MiniMax-H3-Image 33B (50 blocks Int8-ConvRot):**
   - **48 GB GPU (A40 / L40S / RTX 6000 Ada):** `block_swap_layers = 0` (~22.3 GB VRAM total, ~880 ms/step on A40).
   - **32 GB GPU (RTX 5090):** `block_swap_layers = 0` with `gradient_checkpointing = true`.
   - **24 GB GPU (RTX 4090 / L4):** `block_swap_layers = 20` (CPU block-swap enabled).
