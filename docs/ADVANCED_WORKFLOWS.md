# Advanced workflows

[Documentation index](INDEX.md) · [Node parameters](NODES.md) · [Deployment](DEPLOYMENT_AND_RUNPOD.md)

These paths are experimental. The newest additions still need verification with real weights. Graph validation checks wiring and paths only.

## Installation

Start with the standard GPU installer. From the repository root, install the extras needed by your workflow into the Studio environment. Stop and restart Studio after dependency changes.

```bash
cd backend
uv pip install --python .venv/bin/python -c requirements.lock -c requirements-gpu.lock -e '.[language,controls]'
```

On Windows use `.venv\Scripts\python.exe`. Select only the extras needed. Add `qlora` alongside `language` for NF4. Optional dependencies resolve separately from the pinned base installation. Docker users can install extras in a derived image under `/app/backend`. GGUF conversion needs llama.cpp tools `convert_hf_to_gguf.py` and `llama-quantize` on PATH. Use an unquantized text model for conversion.

## Language workflows

Use standalone graphs without a diffusion Trainer Engine. Point `llm_model.path` at a local safetensors model folder with tokenizer files or an accessible Hub ID. For instruction data choose a tokenizer with a chat template. Read JSONL with `llm_dataset_loader`. Example records for separate datasets follow.

```json
{"instruction":"Name a primary color.","output":"Blue"}
```

- For supervised training, connect model and data to `llm_chat_formatter`. Send tokens directly or through `llm_sequence_packer` to `llm_sft_loss`. Wire the model to the loss too. Inspect masked spans before training. Packing requires text and a model supporting 4D attention masks. Set KL weight to match the frozen base predictions. Router weight requires MoE auxiliary outputs. Both default to zero.
- For DPO, ORPO, SimPO or KTO, send model and data through `llm_preference_formatter`, then connect pairs and model to `llm_alignment_objective`. Use records like `{"prompt":"2+2","chosen":"4","rejected":"5"}`. KTO estimates a baseline using other responses. Supply at least two distinct prompt pairs.
- For GRPO, connect model and raw data to `llm_grpo`. Try `{"prompt":"Return only the sum of 2 and 2.","expected":"4"}` in Exact mode. Regex matches the whole answer. JSON checks parsing. Identical rewards give zero group advantage. Each update samples a fresh group. Reduce group size or generated tokens if memory is tight.
- FP8 stores scaled frozen linear weights and expands them for BF16 computation. Initial loading still requires memory for the uncompressed backbone. Adapters are saved under `workspace/models`. Connect the trained model and held-out formatted tokens to `llm_evaluator` for perplexity.

## Video and neural controls

Install FFmpeg and ffprobe on PATH. Connect video media through `video_scene_split`, `video_motion_filter` and optionally `video_temporal_augment`. Preview before MP4 export. Use `video_audio_ops` to replace, normalize or remove audio. Trim before requesting outside frames in `video_ref_builder`. Voice references are excerpts. Tracking uses face detections.

Connect media to `neural_control` and preview its output before pairing with the target. Provide trusted local ONNX weights. Inference uses CPU, float32 NCHW inputs and the graph's static size when available.

| Mode | Required export |
| --- | --- |
| Depth Anything V2 | RGB input and one relative depth map |
| DWPose | Single-person crop, SimCC X then Y outputs with COCO body points |
| RAFT | Video only, two RGB tensors in [-1, 1], final output shaped 1 × 2 × H × W. First frame is black. |

## Checkpoint grid

Connect the Generative Backbone model output to `checkpoint_grid.model`. For a local transformer file also connect VAE weights. Supply semicolon-separated LoRA paths, comma-separated strengths such as `0,0.5,1`, seeds and prompts. Columns select checkpoints, rows select strengths and each prompt/seed gets a PNG under `workspace/samples`. Zero strength is the base. The product of all four counts must be between 1 and 64. Each cell reloads the sampler, so start small.
