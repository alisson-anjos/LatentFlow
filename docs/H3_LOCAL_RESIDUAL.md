# Experimental H3 local residual

Enable **H3 Local Residual (experimental)** on the MiniMax-H3-Video-Ref2VA DiT in the video reference training graph. This changes the adapter type and checkpoint format. Leave it disabled for conventional LoRA training.

The frozen transformer runs a rank-controlled branch after attention projection in zero-based block 44, before AdaLN gating. Its inputs are the target state, aligned source state, pooled picture state and 1024-dimensional source features. The branch starts at zero and directly updates only visible target rows. Downstream attention and decoding can still affect other areas. There is no frame compositing or latent replacement.

## Pilot inputs

- Use edited targets with same-stem text captions plus two separate reference directories for the independent picture and original video. Use multi-control folders. Include both references in the prompt. Audio is ignored.
- Prepare original and edited clips with identical dimensions divisible by 32, at 24 fps and 17n + 5 frames, starting at frame zero without augmentation. Use the same dimensions and length for tracking. Only use the original video to compute the track.
- Save a safetensors file for each target at `track/<stem>.safetensors` under the target directory. Store finite `features[T,H/32,W/32,1024]` and `visibility[T,H/32,W/32]` in [0,1] for visibility, with T = 5n + 2. Use the V-JEPA alignment and OWLv2 fusion in `h3_vjepa2_where.py`. Reject empty tracks during training. Inspect detections before scaling up.
- The pilot used 320 × 192, 22 frames, rank 32, batch 1, AdamW at 0.001, 20 steps, BF16, int8 ConvRot, no assistant adapter and no sampling. Disable auto-resume and start fresh. The local encoder override uses the text encoder checkpoint and a matching tokenizer JSON.
- The exported safetensors file carries format `lf_h3_local_v1` and block metadata. Use a matching experimental loader with the same source track layout. Ordinary LoRA loaders, LoRA resume and built-in sample previews do not implement this format.

A single shared book picture paired with different edited books can test training and routing. It cannot establish reference fidelity. Evaluate on separate clips with the same inference model, prompt, reference, seed and sampler, including cuts where the source object disappears.

## Preparing tracks

Run the offline helper in a separate environment with PyAV, safetensors, torch and the vision models supported by Transformers. The trainer reads only the resulting tensors. For example, with a matching edited target named `targets/19.mp4`, run

```bash
python scripts/h3_source_track.py source/19.mp4 "cell phone" targets/track/19.safetensors
```
