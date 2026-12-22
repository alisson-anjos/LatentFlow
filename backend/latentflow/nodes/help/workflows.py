"""Parameter help for video, language and training workflows."""

HELP = {'video_scene_split': {'params': {'threshold': 'Minimum mean RGB change between frames, from 0 to 1.',
                                  'minimum': 'Discard shorter shots.'},
                       'options': {}},
 'video_motion_filter': {'params': {'motion': 'Average normalized frame difference required to keep a clip.',
                                    'sharpness': 'Minimum average Laplacian variance.',
                                    'dedup': 'Compare duration and eight sampled frames.'},
                         'options': {}},
 'video_temporal_augment': {'params': {'seconds': 'Maximum excerpt length in seconds.',
                                       'variants': 'Number of distinct starting frames to sample.',
                                       'seed': 'Reuse this seed to repeat the same windows.'},
                            'options': {}},
 'video_ref_builder': {'params': {'seconds': 'Maximum excerpt length in seconds.',
                                  'outside': 'Requires unused footage before or after the window.',
                                  'anchors': 'Attach the first and last frame as pictures.',
                                  'voice': 'Extract audio from the start of the selected clip.'},
                       'options': {}},
 'video_audio_ops': {'params': {'strip': 'Disable audio loss and omit the track on export.',
                                'audio': 'Optional audio file aligned to the original timeline.',
                                'normalize': 'Normalize the track with FFmpeg loudnorm.',
                                'lufs': 'Target integrated loudness.',
                                'silence': 'Mute clips at or below this RMS level.'},
                     'options': {}},
 'video_subject_track_crop': {'params': {'width': 'Output width in pixels.',
                                         'height': 'Output height in pixels.',
                                         'alpha': 'Higher values follow the face faster with less smoothing.'},
                              'options': {}},
 'arch_sample': {'params': {'sample_width': 'Output width in pixels.',
                            'sample_height': 'Output height in pixels.',
                            'cfg_scale': 'Strength of prompt guidance.',
                            'output_size_mode': 'Choose the source of output dimensions.',
                            'test_prompts': 'Prompts for sample generation.',
                            'control_input_paths': 'Files used as control inputs.'},
                 'options': {'output_size_mode': {'match_ref_1': 'Match the first reference.',
                                                  'match_ref_2': 'Match the second reference.',
                                                  'model_default': 'Use the model dimensions.',
                                                  'custom': 'Use the specified width and height.'}}},
 'llm_dataset_loader': {'params': {'path': 'File, folder or hf://owner/repo/file.jsonl.',
                                   'limit': 'Stop reading after this many records.'},
                        'options': {}},
 'llm_model': {'params': {'path': 'Local safetensors model folder or Hugging Face ID.',
                          'rank': 'Rank of each trainable low-rank update.',
                          'precision': 'Storage precision of the frozen backbone.',
                          'vision': 'Load the image processor and multimodal model.',
                          'freeze_language': 'Do not add trainable adapters to this component.',
                          'freeze_projector': 'Do not add trainable adapters to this component.',
                          'freeze_vision': 'Do not add trainable adapters to this component.'},
               'options': {'precision': {'FP32': 'Full 32-bit precision.',
                                         'BF16': '16-bit weights with a wide exponent range.',
                                         'NF4': 'Four-bit weights require CUDA and bitsandbytes.'}}},
 'arch_export': {'params': {},
                 'options': {'dtype': {'fp32': 'Full 32-bit precision.',
                                       'bf16': '16-bit weights with a wide exponent range.',
                                       'fp16': 'Half precision weights.'}}},
 'llm_chat_formatter': {'params': {'length': 'Maximum number of tokens per sequence.',
                                   'assistant': 'Ignore prompt tokens in the chat loss using label -100.'},
                        'options': {}},
 'llm_preference_formatter': {'params': {'length': 'Maximum number of tokens per sequence.'}, 'options': {}},
 'llm_sequence_packer': {'params': {'length': 'Maximum number of tokens per sequence.'}, 'options': {}},
 'llm_synthetic_generator': {'params': {'new_tokens': 'Maximum number of tokens to generate per answer.'},
                             'options': {}},
 'llm_evaluator': {'params': {'new_tokens': 'Maximum number of tokens to generate per answer.',
                              'prompt': 'Leave empty to compute perplexity only.'},
                   'options': {}},
 'llm_sft_loss': {'params': {'steps': 'Number of adapter optimizer updates.',
                             'lr': 'Step size for adapter updates.',
                             'neftune': 'Embedding noise strength. Zero disables noise.'},
                  'options': {}},
 'llm_alignment_objective': {'params': {'steps': 'Number of adapter optimizer updates.',
                                        'lr': 'Step size for adapter updates.',
                                        'objective': 'Loss used to rank answer pairs.',
                                        'beta': 'Scale of the preference term.'},
                             'options': {'objective': {'DPO': 'Compare log probabilities against the frozen model.',
                                                       'SimPO': 'Compare average log probabilities with a margin.',
                                                       'ORPO': 'Combine supervised loss with a log odds ratio.'}}},
 'platos_key': {'params': {'text_adapter_steps': 'Number of adapter optimizer updates.',
                           'text_adapter_lr': 'Step size for adapter updates.',
                           'text_validate_every': 'Optimizer steps between validation passes.'},
                'options': {}},
 'llm_reward_verifier': {'params': {'mode': 'Rule for accepting an answer.',
                                    'expected': 'Literal text or regular expression.'},
                         'options': {'mode': {'JSON': 'Parse the answer as JSON.',
                                              'Regex': 'Match the whole answer against a regular expression.',
                                              'Exact': 'Compare trimmed text literally.'}}},
 'model_export_gguf': {'params': {'quant': 'Target llama.cpp weight format.'},
                       'options': {'quant': {'Q4_K_M': 'Smaller mixed four-bit output.',
                                             'Q8_0': 'Eight-bit output for higher fidelity.'}}},
 'validation_evaluator': {'params': {'interval': 'Optimizer steps between validation passes.',
                                     'limit': 'Maximum held-out samples to evaluate.'},
                          'options': {}},
 'prior_preservation': {'params': {'weight': 'Multiplier for base prediction MSE. Zero disables the extra forward '
                                             'pass.'},
                        'options': {}},
 'arch_block_stack': {'params': {'stack_name': 'Name used to identify this stack.',
                                 'num_heads': 'Number of query heads per layer.',
                                 'num_kv_heads': 'Number of shared key and value heads.',
                                 'mlp_ratio': 'Hidden layer expansion factor.',
                                 'num_experts': 'Total experts in each mixture.',
                                 'top_k': 'Experts selected per token.',
                                 'shared_expert': 'Use an expert shared by all tokens.',
                                 'norm_type': 'Normalization applied inside each block.',
                                 'hybrid_full_every': 'Interval between full attention layers.',
                                 'frozen': 'Exclude this stack from optimization.',
                                 'zero_init_residual': 'Start residual outputs at zero.'},
                      'options': {'stack_mode': {'append': 'Add blocks after existing layers.',
                                                 'replace_all': 'Replace all existing blocks.'}}},
 'image_depth': {'params': {'contrast': 'Adjust separation between depth levels.',
                            'smooth': 'Reduce fine variations before rendering.',
                            'invert': 'Select the shade for nearby objects.',
                            'apply_to_guides': 'Apply this operation to guides as well.'},
                 'options': {'invert': {'near_white': 'Nearby objects appear white.',
                                        'near_black': 'Nearby objects appear black.'}}},
 'image_normal': {'params': {'smooth': 'Reduce fine variations before rendering.',
                             'strength': 'Scale surface slopes in the normal map.',
                             'apply_to_guides': 'Apply this operation to guides as well.'},
                  'options': {}},
 'image_lineart': {'params': {'style': 'Choose line polarity or soft edges.',
                              'detail': 'Control retention of small details.',
                              'threshold': 'Minimum edge response to keep.',
                              'apply_to_guides': 'Apply this operation to guides as well.'},
                   'options': {'style': {'lineart_white_on_black': 'White lines on black.',
                                         'lineart_black_on_white': 'Black lines on white.',
                                         'soft_edge': 'Preserve edge gradients.'}}},
 'vlm_critic': {'params': {},
                'options': {'dynamic_vram': {'auto': 'Choose placement using available VRAM.',
                                             'full': 'Keep the model resident on the GPU.',
                                             'off': 'Disable dynamic placement.'}}},
 'arch_clone': {'params': {},
                'options': {'source_mode': {'built_in_preset': 'Copy the selected architecture without its weights.',
                                            'safetensors_file': 'Infer shapes from the checkpoint header.'},
                            'preset': {'FLUX.2 / FLUX.1 (MMDiT Dual + Single Stream)': 'Copy the selected '
                                                                                       'architecture without its '
                                                                                       'weights.',
                                       'MiniMax-H3-Image (33B 50L 24ch DiT)': 'Copy the selected architecture '
                                                                              'without its weights.',
                                       'MOSS-Image (5.1B 42L 32ch Single-Stream DiT)': 'Copy the selected '
                                                                                       'architecture without its '
                                                                                       'weights.',
                                       'Ideogram 4 (12B 34L 32ch Single-Stream DiT)': 'Copy the selected '
                                                                                      'architecture without its '
                                                                                      'weights.',
                                       'Qwen-Image-2.1 (7B 32L 64ch RGBA MMDiT)': 'Copy the selected architecture '
                                                                                  'without its weights.',
                                       'Z-Image / Lumina2 (Single-Stream DiT)': 'Copy the selected architecture '
                                                                                'without its weights.',
                                       'MiniMax-H3 Omni (3D Video + 1D Audio Joint DiT)': 'Copy the selected '
                                                                                          'architecture without its '
                                                                                          'weights.',
                                       'MiniMax-H3 (3D Video DiT)': 'Copy the selected architecture without its '
                                                                    'weights.',
                                       'LTX-2.5 (22B 3D Video + Audio Omni DiT)': 'Copy the selected architecture '
                                                                                  'without its weights.',
                                       'Wan 2.2 (3D Video DiT + CrossAttn)': 'Copy the selected architecture without '
                                                                             'its weights.',
                                       'Head-Swap / Edit DiT (Guide+Target 2D DiT)': 'Copy the selected architecture '
                                                                                     'without its weights.',
                                       'Mini Audio DiT (1D Flow-Matching Audio)': 'Copy the selected architecture '
                                                                                  'without its weights.',
                                       'Qwen4-35B-A3B (Hybrid Linear+Full Attn MoE LLM)': 'Copy the selected '
                                                                                          'architecture without its '
                                                                                          'weights.',
                                       'Qwen3 (GQA Dense LLM)': 'Copy the selected architecture without its weights.',
                                       'SDXL (Residual UNet 2D)': 'Copy the selected architecture without its '
                                                                  'weights.',
                                       'KL-VAE / Latent Upscaler (Conv2D Autoencoder)': 'Copy the selected '
                                                                                        'architecture without its '
                                                                                        'weights.'}}}}


for _node, _help in {'llm_alignment_objective': {'options': {'objective': {'KTO': 'Estimate the KL baseline using at least two '
                                                              'preference pairs.'}},
                             'params': {}},
 'llm_grpo': {'options': {},
              'params': {'beta': 'Penalty for diverging from the frozen policy.',
                         'group': 'Answers sampled per prompt. Larger groups use more memory.'}},
 'llm_model': {'options': {'precision': {'FP8': 'Store frozen linear weights in scaled FP8 and compute in '
                                                'BF16.'}},
               'params': {}},
 'llm_sft_loss': {'options': {},
                  'params': {'kl': 'Match the frozen base distribution on supervised tokens.',
                             'moe': 'Weight of the MoE load balancing loss. Requires router outputs.'}},
 'neural_control': {'options': {'mode': {'DWPose': 'Single person with SimCC X and Y outputs.',
                                         'Depth Anything V2': 'Relative depth with a single output channel.',
                                         'RAFT': 'Two consecutive frames to dense optical flow.'}},
                    'params': {'mode': 'Select the network matching your ONNX file.',
                               'path': 'Local ONNX model with RGB NCHW float inputs.'}}}.items():
    _entry = HELP.setdefault(_node, {"params": {}, "options": {}})
    _entry["params"].update(_help["params"])
    for _param, _choices in _help["options"].items():
        _entry["options"].setdefault(_param, {}).update(_choices)

HELP["llm_grpo"]["params"].update(HELP["llm_reward_verifier"]["params"])
HELP["llm_grpo"]["options"].update(HELP["llm_reward_verifier"]["options"])
HELP["llm_grpo"]["params"].update(HELP["llm_synthetic_generator"]["params"])
for _key in ("steps", "lr"):
    HELP["llm_grpo"]["params"][_key] = HELP["llm_sft_loss"]["params"][_key]

for _kind in ("llm_reward_model", "llm_ppo"):
    HELP[_kind] = {"params": {"steps": "Total optimizer updates.", "lr": "Optimizer learning rate."}, "options": {}}
HELP["llm_ppo"]["params"]["new_tokens"] = "Maximum response length per rollout."
