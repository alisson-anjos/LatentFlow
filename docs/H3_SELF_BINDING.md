# Experimental H3 prompt self-binding

One frozen H3 Qwen3-VL encoder supplies both sides of a Plato's Key calibration. Two short instructions share one structured teacher prompt and the exact same picture and video prefix. No H3 diffusion weights are loaded. This is weak supervision from a prompt template. A structured instruction can still produce a failed edit.

## Workflow

1. Set Dataset Loader to local text and point it to a JSONL file. Use one row per video pair. The files are resolved relative to the manifest. Each split requires at least two unique source videos. Keep references and all variations of each source in one split.
2. Connect Text to one Text Encoder and the Plato's Key Calibrator. Choose H3 Qwen3-VL layer 50 and a local native H3 encoder safetensors checkpoint. Connect the same Conditioning output to Donor and Target.
3. Choose `h3_self_binding`, native backend, ridge, the matching local Target Tokenizer JSON, and a new output filename. Set Calibration Prompts at least as high as the number of manifest rows. The ridge coefficient multiplies the mean diagonal of each centered Gram matrix. The dual solution uses one row per natural instruction. Keep the pilot small because the Gram matrix grows quadratically.
4. Optionally select an Atlas interval. The sampled pass is the first natural instruction. The raw MSE during extraction is measured before fitting. The final metric is the held-out key MSE. Frozen weights have no block gradients.

For an independent reference, supply `"independent_reference": "objects/book.png"` in place of `reference`. This still image takes priority if both are present. An empty field fails validation. Legacy manifests without this field use the first target frame, which can reveal the intended scene. Do not mix the two protocols in quality comparisons.

Example manifest row:

~~~json
{"video":"source.mp4","reference":"target.mp4","old":"truck","new":"car","instruction":"Transform truck into car","split":"fit"}
~~~

Use `validation` for the other split. The first target frame is a proxy for an independent picture. Frames are capped at 512 pixels on the long side. Up to four seconds of the source are resampled at 24 fps and processed using H3's reference layout. The text encoder sees the normal H3 2 fps subsampling. The default teacher is an object swap template. An explicit `teacher` overrides it. Both instruction and teacher must mention the old and new descriptions verbatim with unambiguous token boundaries and end in punctuation. A deterministic second paraphrase is selected per source.

## Interpretation

The experimental `latentflow_h3_binding_v1` file contains three factored residual ridge maps. They act on the final token of the first matching old and new noun phrases and the last token of the instruction. The sequence length and all other states stay unchanged. This is different from text rewriting. The ordinary global Plato's Key loader cannot apply it. Use `latentflow.training.platos_binding.apply_binding` on native H3 states with the matching tokenizer, original prompt, old/new strings and CPU tensors loaded from the key.

The safetensors metadata records raw, mean-shift and key MSE and cosine plus per-role MSE on held-out videos. A lower error alone cannot demonstrate target selection or preservation of scene, motion and cuts. Compare identical seeds for natural instructions, natural instructions with the key, and structured prompts on independent reference pictures and varied clips before considering deployment.

## Inspect validation in Align

Leave **Evaluation Key** empty to fit a key. To inspect an existing H3 binding key, set this field to its local safetensors path and run the same workflow with the original manifest. Only the validation videos are encoded. The workflow skips fitting and writes no key.

Open **Align** in telemetry after validation. Each label identifies the original object (old), replacement (new) or instruction boundary (end), the swap and the paraphrase number. The three states share a PCA projection. The plot displays up to 156 anchors. Top-1 compares against distinct video and role targets in the displayed set, so both paraphrases can match the same target. Cosine uses the full features. The reported MSE covers the full validation split. These measurements do not measure rendered video quality.

## Experimental single-swap role readout

Choose `h3_swap_roles` in the Plato's Key node, connect the same H3 encoder to both inputs, set the tokenizer JSON, select ridge and use a new key filename. Set Calibration Prompts to at least the number of records. A starting value for the ridge coefficient is 0.005. This variant uses the frozen input embedding table only. It does not encode images, run the full transformer or update diffusion weights.

Use one JSON object per line. Each instruction must contain both distinct, non-overlapping noun phrases once. Keep each unordered source and replacement pair within one split, including paraphrases and reversals.

~~~json
{"split":"fit","instruction":"Turn the bike into a scooter.","old":"bike","new":"scooter"}
{"split":"validation","instruction":"Replace the van with the red car.","old":"van","new":"red car"}
~~~

The CPU calibration averages folded token vectors per word, collects four words of context on each side and fits a ridge readout on linear and fixed nonlinear features. Memory for the normal equations is independent of the number of instructions. The exported `latentflow_h3_swap_roles_v1` safetensors contains the folded vocabulary, projection and readout. Use the same tokenizer and check its SHA-256 against the metadata.

At inference, `h3_swap_roles.infer` estimates the two noun phrases. The fixed `instruction` formatter binds them to the guide and picture **before** Qwen encodes the prompt. This differs from a residual hidden-state key. Use a single positive swap with no extra constraints. Check the detected roles before rendering. The formatter drops other details and does not translate object names. Unsupported or ambiguous input can require manual roles.

Validation counts exact matches of all role labels before inference guards. It measures extraction on the specified instruction distribution. Render separate tests using independent object pictures and unseen videos. Compare identical seeds against the original instruction, manually structured prompts and simple explicit binding. Check each shot for the target, remnants of the old subject, preserved motion, background and cuts.
