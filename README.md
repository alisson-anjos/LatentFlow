<p align="center">
  <img src="docs/assets/banner.jpg" alt="LatentFlow — PyTorch-first visual AI training studio" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/alisson-anjos/LatentFlow/actions/workflows/docker-publish.yml"><img src="https://img.shields.io/github/actions/workflow/status/alisson-anjos/LatentFlow/docker-publish.yml?label=Docker%20CUDA%2012.8&style=flat-square" alt="Docker CUDA 12.8" /></a>
  <a href="https://alisson-anjos.github.io/LatentFlow/"><img src="https://img.shields.io/badge/Docs-GitHub%20Pages-6366f1?style=flat-square&logo=githubpages&logoColor=white" alt="Docs" /></a>
  <img src="https://img.shields.io/badge/Pure%20PyTorch-Zero%20Diffusers%20%2F%20PEFT-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="Pure PyTorch" />
  <a href="docs/MULTI_GPU.md"><img src="https://img.shields.io/badge/Multi--GPU-Block%20%26%20Data%20Parallel-10b981?style=flat-square" alt="Multi-GPU" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Languages-EN%20%7C%20PT%20%7C%20ES%20%7C%20ZH%20%7C%20RU-a78bfa?style=flat-square" alt="5 Languages" />
</p>

<h3 align="center">Node-based visual studio for building AI training pipelines and preparing datasets — early preview.</h3>
<p align="center"><strong>PyTorch first: our own pure-PyTorch training engine across all diffusion architectures — no diffusers or peft wrappers.</strong></p>

<p align="center">
  Train LoRAs and DoRAs for <strong>FLUX.2 Klein (4B / 9B)</strong>, <strong>Qwen-Image-2.1</strong>, <strong>MOSS-Image</strong>, <strong>MiniMax-H3 (Image &amp; Video)</strong>, <strong>LTX-2.5</strong>, <strong>MAGI-2 (482B MoE Video+Audio, W4A8)</strong>, <strong>Z-Image / Z-Image-Turbo</strong>, and <strong>Ideogram 4 / 4.6 dev</strong> visually across 1 or multiple GPUs. See <a href="#status">Status</a> and <a href="#multi-gpu-training-native-pure-pytorch">Multi-GPU</a> for what is verified.
</p>

<p align="center">
  Single-port (<code>:8000</code>) FastAPI + ReactFlow + SQLite application · <strong>54 built-in workflow templates</strong>.
</p>

---

## Showcase

[![LatentFlow workflow showcase](docs_site/showcase/poster.jpg)](https://alisson-anjos.github.io/LatentFlow/showcase/)

[▶ Watch the LatentFlow showcase](https://alisson-anjos.github.io/LatentFlow/showcase/) · 1:34

## Multi-GPU Training (Native Pure PyTorch)

LatentFlow provides **two native, single-process PyTorch multi-GPU modes** configurable directly on the **Trainer Engine** node (`Multi-GPU Strategy` + `GPU Count`) — supporting **all 8 native diffusion model families** *(2× A40 verification matrix below covers the first 6)*:

| Strategy | Best For | How It Works | Compatibility |
| :--- | :--- | :--- | :--- |
| **`pytorch_block_parallel`** *(Recommended for large DiTs)* | Fitting large models (MiniMax-H3 33B, LTX-2.5 22B, MOSS-Image, FLUX.2 9B) and cutting per-GPU VRAM | Distributes transformer blocks, LoRA adapters, and frozen `Assistant` hooks evenly across `cuda:0 .. cuda:N-1` while streaming activations with full `autograd` | Works with `int8convrot`, `fp8`, `nf4`, `Automagic`, `CAME`, `Muon`, `AdamW8bit`, auxiliary losses, RL (`GRPO`), and save/resume *(set `block_swap_layers = 0`)* |
| **`pytorch_data_parallel`** *(Native DDP)* | Scaling effective batch size (`batch_size × grad_accum × num_gpus`) across GPUs when each replica fits in VRAM | Holds a replica per GPU, processes different samples concurrently, sums gradients on `cuda:0`, and broadcasts updated weights | Verified save/resume on FLUX LoRA *(does not yet combine with aux losses, RL, or fused-backward optimizers)* |

### Per-Model Multi-GPU Matrix & 2× NVIDIA A40 Verification

| Model Family | Block Parallel | Data Parallel | Verified on 2× A40 (46 GB) — Measured Peak VRAM (`GPU 0` / `GPU 1`) |
| :--- | :---: | :---: | :--- |
| **MiniMax-H3-Image** | ✅ | ✅ | **Pass** — `int8convrot` + V1 Assistant (208 layers): **`11.73` / `10.17` GiB** (`2462 → 1592 ms/step`); `CAME + auto->off`: **`14.23` / `12.68` GiB** |
| **MiniMax-H3-Video (FL2VA / Ref2VA)** | ✅ | ✅ | **Pass** — `FL2VA int8convrot` + V3 Assistant (208 layers): **`11.83` / `10.27` GiB** (`2282 → 1327 ms/step`) |
| **FLUX.2 Klein (4B / 9B)** | ✅ | ✅ | **Pass** — 4B `bf16`: **`5.20` / `3.34` GiB** *(-37.5% vs `8.32` GiB on 1 GPU)*; 4B `fp8_e4m3`: **`3.52` / `2.16` GiB** + save/resume |
| **MOSS-Image** | ✅ | ✅ | **Pass** — Real `bf16` (`OpenMOSS-Team/MOSS-Image-SFT`): **`5.61` / `4.92` GiB** (`1660 → 1057 ms/step`) |
| **LTX-2.5 (22B Video+Audio)** | ✅ | ✅ | **Pass** — Real `int8convrot` + dual video/audio `dataclass` streams: **`12.52` / `9.85` GiB** (`4682 → 3604 ms/step`) |
| **Qwen-Image-2.1** | ✅ | ✅ | **Pass (4-layer structural config)** — **`0.023` / `0.021` GiB** + LoRA save/resume on 2× A40 *(full 7B weights not locally cached during run)* |

> **3-Step Setup:** Open **Trainer Engine** → set `Multi-GPU Strategy = pytorch_block_parallel` (or `pytorch_data_parallel`) and `GPU Count = 2` → on **Generative Backbone**, keep `Training Offloading = none` for block parallel.  
> Full architecture diagram, optimizer compatibility notes, and caveats: **[docs/MULTI_GPU.md](docs/MULTI_GPU.md)** *(3–8 GPU setups and RTX 5090 multi-GPU hardware remain unverified).*

---

## Status

| Area | State |
| :--- | :--- |
| Graph editor, 54 templates, saved workflows (`.json` export), Engine Console auto-scroll, 5 full UI languages (`EN/PT/ES/ZH/RU`) | Working |
| Datasets: local folder, zip, Hugging Face, drag and drop; single image / video / text nodes + Workspace File Manager + Optional References | Working |
| 139 nodes, including Model Architect, Agent World Models, Control-Flow nodes (`dataset_switch`, `noise_schedule_switch`, `loss_gate`, `training_guard`), image/dataset/caption ops ([reference](docs/NODES.md)) | Working |
| Multi-GPU training (`pytorch_block_parallel` & `pytorch_data_parallel`) across native pure-PyTorch models | Verified on 2× NVIDIA A40 for 6 families ([Multi-GPU guide](docs/MULTI_GPU.md)) |
| LoRA / DoRA, block-targeted `target_blocks`, and reference-image edit training: FLUX.2 Klein base 4B and 9B | Working, [verified](docs/NATIVE_MODELS.md) |
| Qwen-Image 2.1 LoRA (T2I Character/Style & Multi-Ref RGBA Edit) | Working, [verified](docs/NATIVE_MODELS.md) |
| Perceptual (DINOv3 / DINOv2 / SigLIP / LPIPS / FFT), face mesh and Loss Mixer in training | Working |
| Weight quantization (`fp8`, `int8`, `nf4`), **DynamicVRAM** async CUDA-stream block swapping & `stream_module()`, and **Auto / Partial Gradient Checkpointing** | Working (`+25%` MOSS / `+27%` FLUX.2 speedups measured on A40) |
| Pure-PyTorch **CAME**, **Automagic (v1–v4)**, **Muon**, **Prodigy**, **SOAP**, **Lion**, per-node history & `node_metrics.jsonl` | Working |
| Universal frozen **Assistant / Context LoRA** hooks & **`clean_end_likeness`** timestep curriculum | Working across all 8 native backends |
| Built-in Qwen3-VL captioner and quality curator (or your own Ollama / LM Studio / vLLM / API) | Working |
| MOSS-Image LoRA (SFT, Character + Face Sim, Style CAME `5e-5`) | Working, [verified](docs/NATIVE_MODELS.md) |
| MiniMax-H3-Image LoRA, text to image and multi reference edit (optional `ostris` V1 or `Fizgig` adapters) | Working, [verified](docs/NATIVE_MODELS.md) |
| MiniMax-H3 Video LoRA: FL2VA, Ref2VA with N references and guide latents (optional V3 training adapters) | Working, [verified](docs/NATIVE_MODELS.md); video sampling not yet verified |
| LTX-2.5 LoRA, text to video with audio | Working, [verified](docs/NATIVE_MODELS.md); video samples not implemented |
| **MAGI-2** (482B MoE, video and sound): LoRA from videos with sound or pictures, few-step DMD2 & 3-stage F1 4-step distillation (Warm-Start + Phased-DMD2 + Video Critic GAN + Flow-GRPO) | Experimental (templates 54, 59, 60 and 61), tested on a tiny model ([LoRA guide](docs/MAGI2_LORA.md), [distillation guide](docs/MAGI2_DMD2.md)) |
| Z-Image / Z-Image-Turbo LoRA (6B single-stream DiT + Qwen3-4B + FLUX.1 16ch VAE) | Working (template 34), unit-tested ([details](docs/NATIVE_MODELS.md#z-image--z-image-turbo)) |
| Ideogram 4 LoRA (12B 34L single-stream DiT + 13-layer Qwen3-VL-8B + FLUX.2 32ch VAE) | Working (template 35), unit-tested ([details](docs/NATIVE_MODELS.md#ideogram-4)) |
| Ideogram 4.6 dev Edit & T2I LoRA (9.3B 34L DiT + 512ch 4×4 ref-latent editing + BF16 / INT8 ConvRot) | Working (templates 41–42), unit-tested ([details](docs/NATIVE_MODELS.md#ideogram-46-dev)) |
| **Model Architect** (Modular From-Scratch Builder, Clone Existing Architectures, Live Visualizer & Comparator, Omni Video+Audio DiT, Audio 1D, Euler Sampling & Standalone Export) | Working (templates 36–39), unit-tested ([guide](docs/MODEL_ARCHITECT.md)) |
| Reinforcement learning (Flow-GRPO) with a vision language model as reward judge, local or OpenAI | Working in short runs (template 02) |
| In-app assistant (OpenAI, Claude, Ollama, LM Studio, local Qwen3-VL / Qwen3.5 / **Qwen4-35B-A3B W4A8** with DynamicVRAM) | Working; tested with OpenAI + local unit tests |
| Plato's Key calibration between Qwen3 / Qwen3-VL encoders | Experimental |
| Google Drive datasets | Not implemented |

**Documentation:** [docs/INDEX.md](docs/INDEX.md) · [Model Architect](docs/MODEL_ARCHITECT.md) · [Multi-GPU Guide](docs/MULTI_GPU.md) · [Node reference](docs/NODES.md) · [Native models](docs/NATIVE_MODELS.md) · [Preparing data](docs/DATASETS.md) · [Assistant](docs/ASSISTANT.md) · [custom_modules/](custom_modules/README.md) · [MCP Server](docs/MCP_SERVER.md) · [CHANGELOG.md](CHANGELOG.md) · [ROADMAP.md](ROADMAP.md)

---

## Highlights

- **Visual pipeline editor:** typed ports, tensor-contract validation, drop-a-wire-on-a-node auto connect, compatible-model auto-sync confirmation when changing the Generative Backbone, **55 curated templates** (including MOSS-Image, FLUX.2 Klein 9B, MiniMax-H3, Qwen-Image-2.1, MAGI-2 W4A8 & EntroPack, Z-Image Turbo, Ideogram 4 / 4.6 dev, Grounded Referring Segmentation, Agent World Models / PPO, and Curriculum Control-Flow LoRA).
- **Dynamic training control-flow (`If` / Curriculum):** `dataset_switch` (step/progress/EMA-loss switching, crossfade, alternating cadence), `noise_schedule_switch`, `loss_gate` (skips aux GPU decode when closed), and `training_guard` (gradient spike skip, auto-save best EMA checkpoint, LR plateau decay, early stop), plus lazy `first_use` dataset encoding, portable latent cache, and one-click Free VRAM.
- **Pure-PyTorch speed & quality controls:** **Auto / Partial Gradient Checkpointing** (`full`, `partial_50`, `partial_25`, `auto` — measured `+25%` step speedup on MOSS-Image & `+27%` on FLUX.2 Klein 4B on A40), genuine **`PureCAMEOptimizer`**, surgical **block-targeted LoRAs** (`target_blocks`, e.g. `single_blocks:1-16` or `double_blocks:0-7,single_blocks:0-1`), universal frozen **Assistant / Context LoRAs**, **`clean_end_likeness`** timestep curriculum, and prioritized PyTorch SDPA **Flash / Efficient** attention kernels.
- **Native multi-GPU training:** block-parallel model distribution (`pytorch_block_parallel`) across native architectures and native data parallel (`pytorch_data_parallel`); see [docs/MULTI_GPU.md](docs/MULTI_GPU.md).
- **Dataset tools:** folder and single-file loaders, augmentation preview, export to `.txt` / `metadata.jsonl`, VLM auto-captioning.
- **Drag and drop from your computer:** drop a file, several files, a folder or a `.zip` onto the canvas; it is uploaded and added as the matching data source node.
- **Workspace file manager:** browse, edit captions, chunked uploads with auto-unzip; inspect the tensors and metadata of `.safetensors`, GGUF, ONNX, PyTorch and NumPy files; see and delete downloaded models.
- **Model tools:** quantize or convert a model (integer W8A8 to W3A8, W4A4, W4A16, int8 ConvRot, nvfp4, fp8, bf16, fp16; round to nearest or GPTQ), for ComfyUI or Hugging Face compressed-tensors, extract a LoRA from two models, merge a LoRA into its base, lower a LoRA's rank.
- **Low memory training & DynamicVRAM:** FLUX.2 Klein 4B templates for 12, 8 and 6 GB cards, plus **DynamicVRAM** (`training/memory/block_swap.py`) with async CUDA-stream block-swap prefetching (overlapping H2D transfer of block `i+1` with GPU compute of block `i`) and `stream_module()` single-layer GPU streaming for large text/vision encoders.
- **Training data panel:** pick the task (T2I, edit, T2V, FL2V, R2V, V2V, A2V), the target and reference folders and the captions in the Dataset Loader; mixed image and video datasets are detected ([guide](docs/DATASETS.md)).
- **LyCORIS adapters:** LoHa, LoKr, GLoRA, OFT, full difference, IA3, and BOFT besides LoRA and DoRA *(IA3 and BOFT currently save/load in Studio layout; the others in ComfyUI layouts)*.
- **In-app assistant:** a draggable chat that builds and explains workflows, finds your data, reads errors and can research papers; you approve what it changes ([guide](docs/ASSISTANT.md)).
- **Training conveniences:** resume or warm start, saved workflows with one-click `.json` export, live Engine Console auto-scroll, a latent and embedding cache reused between runs, and read-only **Model Locations** (ComfyUI, A1111/Forge, SwarmUI, HF cache, or custom folders) to reuse local model files without copying or re-downloading ([how](docs/NATIVE_MODELS.md)).
- **MCP server:** let an AI agent inspect, build, validate and push workflows to your canvas.
- **`custom_modules/`:** add your own nodes, templates and model backends.

---

## Model Support

Trainable today: **FLUX.2 Klein 4B / 9B**, **Qwen-Image 2.1**, **MiniMax-H3** (image and video), **MOSS-Image**, **LTX-2.5**, **MAGI-2**, **Z-Image / Z-Image-Turbo**, and **Ideogram 4 / 4.6 dev (Edit & T2I)**.
Not implemented yet: video decoding for LTX-2.5 samples, slider LoRAs.
Gated repositories (FLUX.2 9B, DINOv3, LTX-2.5, Ideogram 4.6 dev) need a Hugging Face token with the license accepted: save it under
**Settings > Integrations**, set `HF_TOKEN`, or run `hf auth login`.

---

## Simple Installation

Install FFmpeg and ffprobe on PATH for video workflows and backend tests. See [advanced workflows](docs/ADVANCED_WORKFLOWS.md) for optional language, NF4 and neural control dependencies. Local launchers bind to loopback and accept the PORT environment variable. After updating the checkout, rerun the installer to rebuild the frontend before restarting.

### 1. Windows (PowerShell + NVIDIA GPU)
**Prerequisites:** [Python 3.12](https://www.python.org/downloads/), [Node.js 22](https://nodejs.org/), Git, and an NVIDIA driver supporting CUDA 12.8.

```powershell
git clone https://github.com/alisson-anjos/LatentFlow.git
cd LatentFlow
.\scripts\install.ps1
.\scripts\start.ps1
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.

---

### 2. Linux / WSL2 (NVIDIA GPU)
**Prerequisites:** Python 3.12, Node.js 22, Git, and NVIDIA CUDA 12.8 driver.

```bash
git clone https://github.com/alisson-anjos/LatentFlow.git
cd LatentFlow
bash scripts/install.sh
bash scripts/start.sh
```
Before binding to `0.0.0.0`, set `LATENTFLOW_AUTH_ENABLED=true` and `LATENTFLOW_PASSWORD`. Authenticated users have full file access on the host, so share the password only with people you trust.

Open **[http://localhost:8000](http://localhost:8000)** in your browser.

---

### 3. Docker (Local GPU — Single Command)
Pre-built CUDA 12.8 images (PyTorch + Backend + Built Frontend) are published to GHCR after release tag tests and the image build pass:

```bash
docker run --gpus all -p 8000:8000 \
  -e LATENTFLOW_AUTH_ENABLED=true \
  -e LATENTFLOW_PASSWORD=choose-a-strong-password \
  -v $(pwd)/workspace:/app/workspace \
  ghcr.io/alisson-anjos/latentflow:latest
```
Or build locally with Docker Compose:
```bash
docker compose up --build
```

---

### 4. RunPod Cloud GPU — 1-Click Official Template (A40 / L40S / RTX 4090 / RTX 5090)
> **1-Click Deploy:** **[Launch LatentFlow on RunPod](https://runpod.io/console/deploy?template=bev5w551gu&ref=z4bz8o1va7a7)** *(includes referral link supporting LatentFlow development & GPU testing)*

| Setting | Value |
| :--- | :--- |
| **Official Template Link** | **[runpod.io/console/deploy?template=bev5w551gu](https://runpod.io/console/deploy?template=bev5w551gu&ref=z4bz8o1va7a7)** |
| **Container Image** | `ghcr.io/alisson-anjos/latentflow:latest` |
| **Expose HTTP Port** | `8000` (`LatentFlow Studio`) |
| **Volume Mount Path** | `/app/workspace` *(100 GB+ recommended for checkpoints & datasets)* |
| **Env: `LATENTFLOW_AUTH_ENABLED`** | `true` |
| **Env: `LATENTFLOW_PASSWORD`** | `your-strong-password` *(if empty, a random one is printed in the container log)* |
| **Env: `HF_TOKEN`** *(optional)* | `hf_...` *(for gated/private HuggingFace models & datasets)* |

Click **Connect → HTTP Service [Port 8000]** (`https://<POD_ID>-8000.proxy.runpod.net`) and log in.

---

### 5. Vast.ai Cloud GPU — 1-Click Official Template
The launch links below include the maintainer's [Vast.ai referral link](https://cloud.vast.ai/?ref_id=142589).
> **1-Click Deploy:** **[Launch LatentFlow on Vast.ai](https://cloud.vast.ai/?ref_id=142589&template_id=2d050887e030ed924c7664ef01ef472f)**

1. Open the **[Official LatentFlow Vast.ai Template](https://cloud.vast.ai/?ref_id=142589&template_id=2d050887e030ed924c7664ef01ef472f)** (`ghcr.io/alisson-anjos/latentflow:latest`, Port `8000`, 100 GB disk pre-configured).
2. Pick your GPU and set `LATENTFLOW_PASSWORD` in Docker options.
3. Click **Rent**, then open the forwarded HTTP URL for port `8000` and log in!

---

## MCP Server — Control LatentFlow from AI Agents (Easy 30-Second Setup)

LatentFlow includes a built-in **MCP server** (`python -m latentflow.mcp_server`) so AI coding agents (**Claude Code**, **Cursor**, **Antigravity**, **Windsurf**, **Codex**) can inspect nodes, browse/edit datasets & captions, validate graphs, **push workflows live onto your browser canvas**, start and stop runs, and read run history.

### 1. Local LatentFlow (`http://127.0.0.1:8000`)
Add this to your MCP client config (e.g. `~/.cursor/mcp.json`, Claude Desktop `claude_desktop_config.json`, or Antigravity MCP settings):

```json
{
  "mcpServers": {
    "latentflow": {
      "command": "/path/to/LatentFlow/backend/.venv/bin/python",
      "args": ["-m", "latentflow.mcp_server"],
      "env": {
        "LATENTFLOW_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

### 2. Cloud GPU Pod (RunPod / Vast.ai with Password Protection)
Point `LATENTFLOW_URL` at your pod's proxy URL and pass your `LATENTFLOW_PASSWORD`:

```json
{
  "mcpServers": {
    "latentflow-cloud": {
      "command": "/path/to/LatentFlow/backend/.venv/bin/python",
      "args": ["-m", "latentflow.mcp_server"],
      "env": {
        "LATENTFLOW_URL": "https://<your-pod-id>-8000.proxy.runpod.net",
        "LATENTFLOW_PASSWORD": "your-pod-password"
      }
    }
  }
}
```

**Example prompts you can ask your AI agent:**
- *"Inspect my datasets in LatentFlow, build a dataset augmentation workflow, and push it live to my browser canvas."*
- *"Validate my current workflow and explain which nodes are not implemented yet."*

See [docs/MCP_SERVER.md](docs/MCP_SERVER.md) for the full MCP tool reference.

---

## Testing & Verification
```bash
(cd backend && .venv/bin/pytest -q)          # backend suite (isolated SQLite)
(cd frontend && npm run build)               # type check and production bundle
```
Numerical checks against reference implementations are in `scripts/verify_*.py` and need a GPU.
Installs use exact versions from `backend/requirements*.lock`; CI tests them daily, along with the newest allowed versions ([Pinned dependencies](docs/DEPLOYMENT_AND_RUNPOD.md#pinned-dependencies-and-the-test-workflows)).

---

## Reporting Problems

See [how to report a problem](docs/REPORTING_ISSUES.md): there are separate issue forms for workflow failures,
interface problems and requests.

---

## Support LatentFlow
If LatentFlow saves you time or GPU hours, consider supporting development and cloud GPU testing:

- **HuggingFace (Models & LoRAs):** [huggingface.co/Alissonerdx](https://huggingface.co/Alissonerdx)
- **Cloud GPUs (RunPod Referral):** [get.runpod.io/z4bz8o1va7a7](https://get.runpod.io/z4bz8o1va7a7)
- **Buy Me a Coffee:** [buymeacoffee.com/nrdx](https://buymeacoffee.com/nrdx)
- **Bitcoin (BTC):** `bc1ppt8fvqmrz608dthgualt77d8hv3w92sd9383j5l8f4lm8yvmy2mqcnwnvx`
- **Ethereum (ETH):** `0x98f829ba4a36c2ceabd4e9a5ea797b2ff4ff37be`
- **Solana (SOL):** `8FDUk9syzVoyzPgJNHHwtsLv3iyUvRNvAoGTxR8cFWGN`
