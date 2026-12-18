"""Data, dataset and caption nodes."""

_SEED = "Same seed, same random choice: runs can be repeated."
_MATCH = {"name": "Pairs files with the same name (recommended).", "order": "Pairs the first with the first, and so on."}

HELP = {
    "openworld_grounding_dataset": {
        "options": {
            "source_mode": {
                "hf_parquet": "Load a pre-built Hugging Face Parquet dataset with embedded images and multilingual expressions (e.g. Alissonerdx/SuperSAM-v12-dataset).",
                "local_json": "Load a local v12_openworld_dataset.json manifest and its images folder from disk.",
                "build_refcoco": "Stream RefCOCO+, RefCOCOg, and RefCOCO from Hugging Face and optionally translate expressions into PT/ES/ZH/JA with a connected VLM.",
            },
        },
    },
    "dataset_loader": {
        "params": {
            "source_uri": "Folder, Hugging Face dataset id, or zip file / URL, depending on Data Source.",
            "hf_split": "Split of a Hugging Face dataset (usually train).",
            "num_frames": "Frames per video clip (models need 4k+1 or 8k+1 counts; they are adjusted).",
            "target_fps": "Frame rate videos are resampled to.",
            "caption_json_file": "File with the captions when Caption Format is metadata JSON.",
            "caption_json_key": "Field of each JSON entry that holds the caption.",
            "trigger_word": "Word added to every caption (blank: none).",
        },
        "options": {
            "source_type": {"local_folder": "A folder on this machine.", "huggingface": "A dataset on the Hugging Face Hub.",
                            "zip_archive": "A zip file or URL, extracted once.", "google_drive": "Google Drive."},
            "data_format": {"media_captions": "Pictures / videos / audio with captions: the layout every training reads.",
                            "referring_annotations": "Referring-segmentation tables (RefCOCO family: polygons and sentences per "
                                                     "object) plus their pictures, from a folder on this machine or Hugging Face "
                                                     "dataset repos (comma-separated, one per annotation set)."},
            "modality": {"image": "Pictures only.", "video": "Videos only.", "mixed": "Both, each in its own buckets.",
                         "text": "Text only (Plato's Key prompts).", "vlm_image_text": "Picture and text pairs for vision models."},
            "resolution": {"512x512": "Fast, small.", "768x768": "Medium.", "1024x1024": "Standard for image models.",
                           "1344x768": "Wide 16:9.", "832x480 (Video)": "Small video.", "1280x720 (Video)": "720p video.",
                           "custom": "Width and height of your choice."},
            "caption_mode": {"same_name_txt": "photo.png + photo.txt (the common layout).",
                             "metadata_json": "One JSON / JSONL file with every caption.",
                             "folder_trigger": "The name of the folder each file is in is its caption (underscores become spaces).",
                             "fixed_text": "Every item gets the Default Caption; .txt files are ignored.",
                             "vlm_auto": "Captions written by a connected VLM node."},
            "dataset_task": {
                "auto": "Read back from the folders: clips with only guide folders are V2V, with other folders R2V.",
                "t2i": "Text to image: pictures and captions.",
                "r2i": "Edit / reference to image: pictures with reference folders.",
                "t2v": "Text to video: clips and captions.",
                "fl2v": "First / last frame to video: the clip's own first and last frames.",
                "r2v": "Reference to video: clips with reference picture folders.",
                "v2v": "Video to video: clips with guide clip folders laid on the timeline.",
                "a2v": "Audio to video: clips with audio folders.",
            },
            "guide_mode": {"none": "Plain text to image / video training.",
                           "same_name_folder": "Edit pairs: a guide folder with the same file names as the targets.",
                           "multi_control_folders": "Several guide folders (control_1, control_2, ...) for multi reference.",
                           "first_last_video_frames": "The first and last frames of each clip are the guides (FL2VA).",
                           "metadata_json_key": "Guide paths read from the metadata JSON."},
            "iteration_mode": {"all_once": "Every file, cycled until training ends.", "first_n": "Only the first N files.",
                               "last_n": "Only the last N.", "range_slice": "Files from Start to End.",
                               "random_n": "N files chosen at random.", "fixed_count": "Exactly N items, repeating if needed.",
                               "continuous_loop": "Loops forever in order; training decides when to stop."},
            "sort_by": {"name_asc": "By name A to Z.", "name_desc": "By name Z to A.", "modified_newest": "Newest first.",
                        "modified_oldest": "Oldest first.", "random": "Shuffled."},
            "preview_mode": {"side_by_side": "Target and guide together.", "target_only": "Only the target.",
                             "guide_only": "Only the guide.", "off": "No preview (faster with big datasets)."},
            "mask_source": {"none": "No masks: the loss sees the whole picture.",
                            "mask_folder": "A greyscale picture per target, same name, in a mask folder (white = train).",
                            "alpha_channel": "The transparency of each picture: opaque = train, transparent = ignore."},
        },
    },
    "dataset_augment": {
        "params": {"hflip_prob": "Chance of mirroring each picture.", "color_jitter": "Random brightness / colour change strength.",
                   "caption_dropout": "Chance of training a step with an empty caption: helps the model work without the trigger "
                                      "and with classifier-free guidance."},
        "options": {"crop_mode": {"smart_center_crop": "Crops to the bucket keeping the centre.",
                                  "random_crop": "A random crop each time (augmentation).",
                                  "letterbox_pad": "Fits the whole picture and pads (nothing is cut)."}},
    },
    "dataset_filter": {"params": {"min_vlm_score": "With a VLM score connected: drops pictures scored below this.",
                                  "min_resolution": "Drops pictures whose short side is smaller.",
                                  "deduplicate": "Drops near-identical pictures (perceptual hash)."}},
    "bucket_planner": {
        "options": {"bucket_step": {"16": "Finest aspect steps.", "32": "Usual.", "64": "Fewer, larger buckets."},
                    "temporal_crop_mode": {"random_window": "A random part of each clip each time.",
                                           "head_crop": "Always the start of the clip.",
                                           "uniform_stride": "Frames spread over the whole clip."}},
    },
    "latent_cache": {
        "params": {"cache_dir": "Where encoded latents and captions are kept.",
                   "reuse_existing": "Reuse what is already encoded when files and settings have not changed."},
        "options": {"storage_dtype": {"bf16": "Half size, same as training.", "fp16": "Half size.",
                                      "fp8": "Quarter size, small loss."}},
    },
    "load_image": {"options": {"resolution": {"native": "As it is."} | {r: f"Resized to {r}." for r in
                                              ("512x512", "768x768", "1024x1024", "1536x1536", "2048x2048")}}},
    "load_text": {"params": {"text_content": "One prompt per line (inline), or the file path."},
                  "options": {"text_source": {"inline_text": "Text typed in the node.", "file_path": "A .txt, .json or .jsonl file."}}},
    "load_video": {"params": {"caption": "Caption used for this clip."}},
    "save_to_disk": {
        "options": {
            "save_format": {"images_and_txt": "Pictures plus same-name .txt captions.", "video_mp4_and_txt": "MP4 clips plus captions.",
                            "metadata_jsonl": "One JSON line per item.", "metadata_json": "One JSON file.",
                            "raw_text_only": "Only the text.", "auto_by_input": "Chosen from what is connected."},
            "image_ext": {"png": "Lossless, larger.", "webp": "Small, high quality.", "jpg": "Smallest, lossy, no transparency."},
        },
    },
    "video_frame_extractor": {
        "options": {"extraction_mode": {"sharpest_keyframes": "The sharpest frame of each stretch.",
                                        "every_n_frames": "Every N-th frame.", "fixed_fps": "At a fixed rate.",
                                        "scene_change_detect": "One frame per scene change.",
                                        "first_middle_last": "Three frames per clip."}},
    },
    "create_image": {
        "params": {"width": "Width in pixels.", "height": "Height in pixels.", "count": "Pictures to create.",
                   "colour_a": "First colour.", "colour_b": "Second colour.", "cell": "Square size of the checkerboard.",
                   "words": "Text drawn (text kind).", "seed": _SEED, "caption": "Caption given to each picture."},
        "options": {"kind": {"colour": "Flat colour.", "gradient": "From A to B.", "noise": "Random noise.",
                             "checkerboard": "Squares of A and B.", "text": "Text on a plain background."}},
    },
    "dataset_merge": {"params": {"unique": "Keep only one copy of a file present in several streams."}},
    "dataset_pair": {"params": {"skip_unmatched": "Drop targets that have no guide (otherwise an error names them)."},
                     "options": {"match": _MATCH}},
    "dataset_repeat": {"params": {"times": "How many times each item appears."}},
    "dataset_sample": {
        "params": {"count": "Items kept.", "step": "Keep every n-th item.", "seed": _SEED},
        "options": {"mode": {"shuffle": "Same items in random order.", "random": "Count items at random.",
                             "first": "The first Count items.", "every_nth": "Every n-th item."}},
    },
    "dataset_sort": {"params": {"descending": "Largest first."},
                     "options": {"by": {"name": "File name.", "caption_length": "Caption length.",
                                        "pixels": "Picture size.", "score": "VLM score."}}},
    "dataset_split": {"params": {"validation": "Share held out of training (0.1 = 10%).", "seed": _SEED}},
    "sheet_merge": {"params": {"columns": "Pictures per row.", "per_sheet": "Pictures per grid.", "tile": "Size of each cell.",
                               "gap": "Space between cells.", "colour": "Background colour."}},
    "sheet_split": {"params": {"rows": "Rows of tiles.", "columns": "Columns of tiles.", "gap": "Space between tiles to skip."}},
    "video_trim": {"params": {"start": "Start time in seconds.", "duration": "Length in seconds.",
                              "fps": "Frame rate of the trimmed clip."}},
    "caption_affix": {"params": {"prefix": "Text put in front (not repeated if already there).",
                                 "suffix": "Text put at the end.", "separator": "Text between them and the caption."}},
    "caption_clean": {"params": {"remove": "Phrases removed, separated by |.", "lowercase": "Make everything lowercase.",
                                 "strip_quotes": "Remove quotes around the caption.", "single_line": "Join lines into one.",
                                 "max_words": "Cut longer captions."}},
    "caption_combine": {"params": {"separator": "Text between the two captions."}, "options": {"match": _MATCH}},
    "caption_filter": {"params": {"contains": "Words to look for, separated by |.", "min_words": "Drop shorter captions."},
                       "options": {"action": {"keep": "Keep only items whose caption has a word.",
                                              "remove": "Drop items whose caption has a word."}}},
    "caption_replace": {"params": {"find": "Text (or pattern) to find.", "replacement": "Replacement text.",
                                   "regex": "Find is a regular expression.", "ignore_case": "Ignore upper / lower case."}},
    "caption_shuffle": {"params": {"separator": "Character between tags.", "keep_first": "Tags at the start that stay in place "
                                   "(the trigger).", "drop": "Chance of dropping each other tag.", "seed": _SEED}},
    "caption_template": {"params": {"template": "Pattern with {caption}, {filename}, {folder}, {index} and {score}."}},
}

#: what each list setting decides (its choices are explained in HELP)
LIST_SETTINGS = {
    "dataset_loader": {
        "source_type": "Where the dataset comes from.",
        "mask_source": "Where the loss masks of a Masked Loss node come from.",
        "resolution": "Size pictures are trained at (aspect buckets keep the area)."
    },
    "dataset_augment": {
        "crop_mode": "How pictures are fitted to their bucket."
    },
    "latent_cache": {
        "storage_dtype": "Number format of the cached latents."
    },
    "load_image": {
        "resolution": "Size the picture is loaded at."
    },
    "load_text": {
        "text_source": "Where the text comes from."
    },
    "caption_filter": {
        "action": "What happens to items whose caption contains one of the words."
    },
    "caption_combine": {
        "match": "How captions of the two streams are paired."
    },
    "dataset_sample": {
        "mode": "Which items are kept."
    },
    "dataset_sort": {
        "by": "What the stream is ordered by."
    },
    "dataset_pair": {
        "match": "How targets and guides are paired."
    },
    "create_image": {
        "kind": "What is drawn."
    }
}
