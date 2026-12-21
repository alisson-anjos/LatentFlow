# The in-app assistant

> Back to [Documentation Index](./INDEX.md)

A small orb on the canvas that opens a chat. It knows the studio, works it through tools and answers in the language
you write in. It is optional: switch it off in its settings or in Studio Settings. Training never depends on it.

## Setting it up

Open **Studio Settings → Assistant**, or open the orb and use its settings button.

| Setting | Meaning |
| :--- | :--- |
| Provider | Ollama, LM Studio, OpenAI, Claude, native Qwen3-VL, or optional Transformers inference (Qwen3.5 & **Qwen4-35B-A3B W4A8**). Keys and addresses for remote providers are set under **Integrations**, which has a "How to set this up" note with the official page for each |
| Model | Picked from the provider's own list (including `Qwen4-35B-A3B (W4A8)`, which auto-downloads `Alissonerdx/TE-PK-Minimax-H3/text_encoders/qwen4_35b_a3b_w4a8_gptq.safetensors`), or typed / pasted as a Hugging Face URL or local `.safetensors` path |
| History | One conversation per workflow tab, or one for everything |
| Context (tokens) | How much the model can read. Older messages are dropped to fit. With Ollama or LM Studio, set the same length where the model is loaded (Ollama `num_ctx` or `OLLAMA_CONTEXT_LENGTH`, LM Studio Context Length) |
| Longest reply (tokens) | Upper limit of each answer |
| Think before answering | Local transformers models only: the model reasons first (slower, fewer tool mistakes); the reasoning is not shown |
| **DynamicVRAM** | Local providers (`Qwen3-VL (PyTorch)` & `Qwen3.5 / Qwen4 (Transformers)`): `auto` keeps as many layers on GPU as fit with 2 GiB headroom and streams the rest; `full` keeps ~0 MB idle VRAM and streams 1 layer at a time; `off` keeps the whole model on GPU. When `auto`/`full` is enabled on native `Qwen3-VL`, the assistant can answer **safely during an active training run** (auto-falling back to CPU if free VRAM drops below 2 GiB or on OOM) |
| Approvals | Ask before every change (default); change workflows without asking but ask for the rest; approve everything |
| Let it look at pictures | Dataset images, run samples and workflow drawings are sent to the chosen model |
| Research tools | Papers, models, code and web pages. Queries leave your machine |
| **Hugging Face MCP** | Enabled by default (`https://huggingface.co/mcp`): lets the assistant list/inspect your public or private Hugging Face datasets and models using the `HF_TOKEN` from **Integrations** |

For Transformers inference, install `pip install -e '.[inference]'` from `backend/`. Models newer than the last transformers release (Qwen4) need `pip install -e '.[inference-dev]'`, which installs transformers from source at a tested commit. This option loads lazily and keeps
`trust_remote_code=False`. The native provider remains available; training never uses this optional backend.

## What it can do

| Tools | Needs approval |
| :--- | :--- |
| Read node types, templates, tabs; whole workflow as JSON (hidden defaults included); validate | no |
| Draw a workflow with the problem nodes outlined; look at dataset pictures and run samples | no (pictures must be allowed) |
| Create a workflow from a template, change settings of a tab, insert a node on a wire (for example noise after the dataset), add nodes and rewire them (for example references made from the targets: Grayscale into a Pair Builder), organise it, show a hand built one | yes |
| Read LatentFlow's guides (datasets, models, nodes, Model Architect, Model Atlas, multi-GPU, grounded segmentation, deployment, MCP, extending) | no |
| Find datasets, browse (with pagination & search) and read workspace files; GPU and disk status; run history, logs and `review_training_samples` spike diagnostics; the training queue; wait for a run to finish (up to 15 minutes per call) | no |
| Write a file, start (including Run Up To Here via `target_node_id`), queue, cancel queued, save checkpoint now, exclude/restore live samples, free VRAM, or stop a run | yes |
| arXiv, Hugging Face Papers and Hub, GitHub, read a public page, web search (SearXNG, Brave, Tavily, Google) | no (research must be enabled) |
| Built-in Hugging Face MCP (`hf_whoami`, `hf_fs`, `hub_repo_details`) | no for read-only tools (enabled by default) |

An action that could only fail (unknown node, unknown setting, a value that is not an option) is returned to the
model to correct before you are asked anything. It will not switch on simulation mode unless you ask for a demo.

"Approve everything" lets it start runs, write files and use external tools without asking, including after reading
web pages or papers, whose text could try to steer it.

## External MCP servers

Open **Assistant settings → MCP Servers** to manage built-in (`huggingface`) and remote HTTP MCP servers directly in the UI (tokens are masked and stored in SQLite; only `http://` / `https://` URLs are allowed from the UI).

For local `stdio` servers (`npx`, Python commands), edit `workspace/assistant_mcp.json` on disk (read from disk only so local shell commands cannot be injected from the browser):

```json
{
  "servers": [
    {"name": "papers", "command": ["npx", "some-mcp-server"], "env": {}, "read_only": true},
    {"name": "remote_tool", "url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}, "read_only": true}
  ]
}
```

Tools of a server not marked `read_only` (and not advertising `readOnlyHint: true` when trusted) wait for approval.

## What has been tested

End to end with OpenAI models. Claude, Ollama, LM Studio, the local Qwen3-VL provider, web search with a key and a
real external MCP server have automated tests against stand-ins at most, not against the real service.

## Code

`backend/latentflow/assistant/`: `mcp/` (modular MCP client: `types.py`, `transports.py` HTTP/stdio, `registry.py` built-in/SQLite/disk, `adapter.py`), `providers/` (one adapter per service), `tools/` (one module per concern), `prompt/` (written sections plus a catalogue generated from the registry), `conversation/` (loop, approvals, history). Interface in `frontend/src/components/assistant/` (`McpServersPanel.tsx` for MCP management).

Use `read_guide` with `ADVANCED_WORKFLOWS` for [language, video, neural control and checkpoint examples](ADVANCED_WORKFLOWS.md). Inspect the live schema with `get_node_type` before connecting ports.
