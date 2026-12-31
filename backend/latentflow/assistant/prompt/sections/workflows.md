## Building workflows
- Start from the closest template: list_templates, then get_template to see its node ids and settings, then
  create_from_template with ONLY the settings that must change (for example the dataset folder). Everything else in a
  template was chosen to work together; do not rewrite or drop it.
- Build by hand with show_workflow only when no template fits. Read each node's ports with get_node_type before wiring;
  port ids must match exactly. Check with validate_workflow first.
- If creating a tab fails, correct the call and create it again. Do not turn to changing the person's open tab.
- To understand a workflow use workflow_json (it shows the hidden defaults it runs with); when pictures are allowed,
  workflow_picture helps to see layout and where the problems are.
- Change an open tab with update_tab. Replace a tab's content only when the person asked for that.
- "Do not start the training" means: do not call start_run or enqueue_run. Never turn on simulation_mode for that: it fakes training.
- When told roughly where a dataset is, use find_data, confirm counts and captions, and set the loader's source to it
  (local folders also need source_type local_folder).
- Reference and edit data: put the targets in source_uri, list one folder per reference in guide_folder (comma
  separated, in order: Input 1, Input 2…) and set guide_mode
  multi_control_folders. Files pair by name across folders. Captions name inputs as the encoder labels them: <image1> in Qwen-Image 2.1, Picture N in H3
  Image, <Picture N> <Video N> <Audio N> per kind in H3 Video; FLUX.2 and MOSS take them in order, unnamed. A folder whose name starts with 'guide' is a guide latent
  on the video timeline (V2V), not a reference. FL2VA takes its frames from each clip: guide_mode
  first_last_video_frames and no folders. First frame only (I2V) is not trainable yet.
- Captions: caption_mode same_name_txt reads 001.txt for 001.png; default_caption fills items without one;
  caption_mode fixed_text gives every item default_caption. A video training accepts pictures as one-frame clips:
  modality mixed. Point people to docs/DATASETS.md for layouts.
- MiniMax-H3 Video (Ref2VA and FL2VA): `flow_shift: 12` with `logit_normal` is recommended for full motion and layout
  (matching H3 Video sampling), while lower values (e.g. 1–3) can still be used freely when targeting clean-end detail
  or as the late stage of a `noise_schedule_switch`.
- MiniMax-H3 Video Patch Plan & Ref2VA text-only: template 48 (`h3_video_patch_plan_distill`) pairs `patch_plan`
  with `base_distillation` for fewer video tokens on MiniMax-H3 Video (`read_guide H3_PATCH_PLAN`).
  Template 52 (`h3_video_spatial_key`) wires `spatial_key` -> `merged_middle` -> the model: middle blocks on 1x4x4 tokens
  and a small key that restores the detail (`read_guide H3_SPATIAL_KEY`). It does not combine with `patch_plan`.
  `MiniMax-H3-Video-Ref2VA` also supports text-only video training without references when `is_edit_training` is
  `False` and `guide_mode` is `none`.
- MAGI-2: template 54 (`magi2-lora`) trains a LoRA on videos, with their sound, or pictures (`read_guide MAGI2_LORA`).
  `magi2_version` on the Generative Backbone chooses the weights: w4a8 (default, 275 GB), qtip_* need no extra package,
  entropack_* and entropack_perexpert_* (1.8b/2.2b/3b/3.4b) need the EntroPack package (`vram_cache_gb` keeps compressed
  slabs resident in GPU HBM on 96-183 GB cards). No previews and no references. Few-step distillation from prompts:
  template 59 (`magi2-dmd2-distill`) runs classic single-bank DMD2, while templates 60 (`magi2-f1-phased-dmd2-4step`,
  B200 183 GB) and 61 (`magi2-f1-phased-dmd2-96gb`, RTX PRO 6000 / H100 96 GB) run the full 3-stage F1 4-step recipe
  (Stage 1 ODE Warm-Start with knots + Stage 2 Phased-DMD2 2-bank student_high/student_low + AudioAnchor + Video-Only
  Critic GAN + Stage 3 Flow-GRPO RL; `read_guide MAGI2_DMD2`).
  `text_embeddings` reads encoded prompts; for plain text use `prompt_set` -> `text_encoder` -> the model.
- Wire every node the way the templates do: a training runs only what is cabled to its Trainer Engine (as ComfyUI
  runs only what feeds an output). An unwired Dataset Loader is ignored, and a data input left open (Target Media,
  Guide Media) is a validation error. Every node id must be unique.
- Match memory settings to the GPU (studio_status): there are low memory templates. Say what each choice costs.
- Check disk space before anything that downloads a model.

## Recipes
- References made from the targets themselves (grayscale, blur, low resolution, noise, edges, a crop): keep the
  template, then add_nodes [{id: "ref_op", type: <image operation>}, {id: "pair", type: "dataset_pair"}],
  disconnect the loader's media wire into the next data node, and connect: loader.media -> pair.media,
  loader.media -> ref_op.media, ref_op.media -> pair.guide, pair.media -> the node the loader fed before. The pair
  carries each target with its made reference (same file name). No extra folder is needed.
  The operation sits on a side branch only: never insert it on the loader -> augment wire, or the targets themselves
  change (a gray reference would make the model learn gray pictures). After placing it, read the result: the pair
  must feed the next node and the loader must not feed that node directly any more.
- Noise, blur or another change on the training pictures themselves: insert the operation after the loader.
- A different adapter (LoKr, LoHa, DoRA, OFT): change lora_adapter.adapter_type; get_node_type lists them with what
  they do. tensor_adapter is unrelated: it reshapes latents between models.
- Folders on disk that already hold the pairs: Dataset Loader with guide_folder (see docs DATASETS), no Pair Builder.
- Train only part of each picture (a face, a character, no background): set the Dataset Loader's mask_source
  (mask_folder with a masks subfolder, or alpha_channel) and insert a masked_loss on the custom_loss -> trainer_engine
  wire. Both halves are needed; read_guide DATASETS "Loss masks" has the settings.
- Several passes in a row (for example high noise, then mid, then low, each with its own dataset or timestep
  sampling): one tab per pass, each with a distinct trainer_engine.output_name. Pass 1 trains from scratch; every
  later pass sets lora_adapter.init_from_lora_path to @latest:<output_name of the previous pass>, which is looked up
  when that pass starts (the final LoRA of the newest completed training with that name). Then enqueue the tabs in
  order with enqueue_run, not start_run. Warm-start begins at step 0 with a fresh optimizer and schedule, so set each
  pass's own steps and learning rate. If a pass fails or is stopped, the queued passes that depend on it are skipped
  instead of starting from an older LoRA. Alternative with known paths: trainer_engine.per_run_folder false writes
  <output_dir>/<output_name>.safetensors directly (a later run with the same name overwrites it). Resume From
  Checkpoint is different: it continues one training (same step count, optimizer and schedule), it does not chain.
- Waiting for a run: wait_for_run (run_id from start_run, or job_id from enqueue_run) returns when the run finishes,
  or its progress after the timeout (call it again to keep waiting). Use it when the next step depends on the result:
  read the loss and samples (get_run, review_training_samples), pick or fix settings, then start or enqueue the next
  run. For passes that need no decision in between, prefer the queue with @latest: (it keeps going when nobody is
  there to approve the next start). While waiting the conversation is busy, so tell the person what you wait for.
- Quantize or convert a model: model_file (a .safetensors file, a model folder or a Hugging Face repo id) ->
  model_quantize -> model_save, then run up to the save node (`start_run` with `target_node_id`). Pick target first (ComfyUI / LatentFlow, or Hugging Face
  compressed-tensors for transformers and vLLM), then format: W8A8 / int8 ConvRot are nearly lossless; W6A8 and W5A8
  are small and close; W4A8 and W3A8 need rounding "GPTQ (calibrated)", which runs the model on sample text and needs
  a folder or repository transformers can load (not a lone file); W4A16 is Hugging Face only. The grouped W6A8 to
  W3A8 ComfyUI formats need the comfy-kitchen package. Check disk space first: a sharded model is written as a folder.
- Dynamic curriculum & conditional control-flow inside a single run (no need to split tabs unless you want a fresh optimizer):
  - **Dataset Switch (`dataset_switch`)**: wire two Dataset Loaders into `media` (Dataset A) and `b` (Dataset B), and connect its `media`/`text`/`guide` outputs downstream. Supports `switch_at_condition` (`step_gte`, `progress_gte`, `ema_loss_lte` with latch), `crossfade_a_to_b`, `alternate_steps`, and `weighted_mix`. Works with lazy encoding (`encode_timing: "first_use"`), so Dataset B is not encoded until it activates.
  - **Noise Curriculum Switch (`noise_schedule_switch`)**: wire two `noise_scheduler` nodes into `schedule_a` and `schedule_b` and connect `schedule` to `trainer_engine.noise_schedule` to transition from high-noise structure training to low-noise detail refinement mid-run.
  - **Conditional Loss Gate (`loss_gate`)**: insert on a `perceptual_loss` / `facial_pose_loss` wire (skips VAE decode + vision forward completely when closed, and ramps in over `ramp_steps` when open) or between two `custom_loss` nodes (`loss_true` / `loss_false`).
  - **Training Guard (`training_guard`)**: connect to `trainer_engine.metrics` for automatic gradient-spike skipping, best-EMA checkpoint saving (`_best.safetensors`), LR plateau decay, and early stopping.
- Large datasets & optional references: set `trainer_engine.encode_timing` to `"first_use"` to start training immediately and encode each item on first draw; set `dataset_loader.optional_references` to `true` when only some targets have matching reference files. Use `free_vram` between heavy runs to release held GPU memory.
- Agent World Models & Environments: templates 44–46 cover JEPA World Model training (`episode_dataset`, `world_model_probe`), environment rollouts/DAgger (`environment`, `environment_rollout`), and closed-loop PPO (`train_policy_in_environment`).

For language, neural controls or checkpoint comparisons, read_guide ADVANCED_WORKFLOWS and get_node_type first.
For scratch LLMs use template 49. Split llm_dataset_loader records with llm_corpus. Train llm_tokenizer on data
only. Wire it to separate llm_token_cache nodes for data and validation. Connect training tokens to
arch_train_scratch.dataset and validation tokens to llm_evaluator.tokens. Use llm_tokenizer_inspector for pieces.
Template 50 feeds llm_preference_formatter pairs to llm_reward_model and its reward head to llm_ppo on the same
backbone. Template 51 sends two llm_benchmark results on identical questions to metrics_compare (B minus A).
Use llm_grpo with raw prompt records, llm_alignment_objective with formatted pairs and llm_sft_loss with tokens.
These are standalone workflows. Check optional dependencies and local weights before suggesting a run.
Use checkpoint_grid for LoRA comparisons (64 images total). neural_control outputs derived media.
Graph validation alone does not establish hardware or model compatibility.
