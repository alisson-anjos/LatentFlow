# VLM-Grounded Referring Segmentation

> Back to [Documentation Index](./INDEX.md)

Train a small adapter that lets a frozen VLM's own grounding mechanism drive a frozen promptable
segmenter. The VLM understands the request (any language, optional reference pictures); the segmenter
draws exact edges and, later, tracks the mask through video. Both stay frozen; only the adapter learns.

Template: **VLM-Grounded Referring Segmentation (Molmo-3 → SAM 3.1)**.

## Graph

```
Dataset Loader (format: referring_annotations) ──text──> LLM / VLM Encoder (readout: grounding_heads)
        │                                              │ conditioning
        │ media                                        v
        │                                Tensor Adapter (grounding_prompt_tokens)
        │                                              │ prompt tokens + dense prior
        └──────────────> Segmentation Model (SAM 3.1, frozen) ──> Segmentation Loss ──> Trainer Engine
                                                                        Optimizer ──────┘
```

| Node / setting | Role |
| :--- | :--- |
| Dataset Loader, `data_format = referring_annotations` | RefCOCO-family parquet tables (polygons and sentences per object) plus the COCO pictures (folder or `train2014.zip`, read in place). **This Machine**: a folder with one sub-folder per set (`<set>/data/<split>-*.parquet`), chosen in **Annotation Sets**. **Hugging Face**: comma-separated dataset repos, one per set (default `jxu124/refcoco,jxu124/refcocoplus,jxu124/refcocog`); only their parquet tables are downloaded, once. Training reads `train`; validation reads `validation`. |
| LLM / VLM Encoder, `readout_mode = grounding_heads` | Reads Molmo-3's pointing and mask-query heads by teacher forcing the start of its grounding output, with no text generation. **Single Forward Pass** (default) gives one prefill and one instance. Off, it runs the model's own point-then-mask steps for several instances. Reference pictures are restricted so that only the last (target) image can be pointed at. |
| Tensor Adapter, `adapter_kind = grounding_prompt_tokens` | Each instance becomes `prompt_tokens` tokens from its query states, plus one token pooled from the segmenter's own features with the native soft mask, plus a presence embedding. It also builds a zero-initialised dense prior that is added to the segmenter's last feature level, so at step 0 the image side is unchanged. Tokens are scaled to the segmenter's text-token RMS. |
| Segmentation Model | SAM 3.1 or SAM 3 detector (encoder, DETR decoder, presence and mask heads) with prompt tokens in place of its text encoder. |
| Segmentation Loss | One-to-one match of the best query (dice cost), focal + dice on its mask, focal on all scores and BCE on presence. A share of samples gets another picture's caption and an empty target, so the model learns "not here". |
| Trainer Engine | `max_steps`; `grad_accum` is the number of samples per step; `save_every_steps` is the validation interval. The best validation cIoU is kept as `<output_dir>/<output_name>.safetensors`. |

Validation reports cIoU, mIoU, prec@0.5 and no-target accuracy for the fused model, and the same
numbers for the VLM's native masks as a baseline, in the log and on the Tensor Adapter node.

## Requirements

- `transformers` (inference only, used to run the VLM) and `pyarrow` (to read the tables).
- The segmenter's PyTorch package (`sam3_lib`), installed or pointed to by **Model Code Folder** / `SAM3_LIB_PATH`.
- About 20–30 GB of VRAM in bf16.
