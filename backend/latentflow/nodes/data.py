from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType


@register_node
class DatasetLoaderNode(BaseNode):
    spec = NodeSpec(
        type="dataset_loader",
        title="Dataset Loader",
        category="Data",
        icon="database",
        accent="#38bdf8",
        description="Loads image, video or mixed (image + video) datasets from a folder or Hugging Face, with captions and reference or guide folders paired by file name.",
        inputs=[],
        outputs=[
            PortSpec(id="media", label="Target Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Prompt / Text", port_type=PortType.TEXT_BATCH),
            PortSpec(id="guide", label="Guide / Edit Ref", port_type=PortType.GUIDE_BATCH, required=False),
        ],
        params=[
            ParamSpec(
                name="source_type",
                label="Data Source",
                kind="select",
                default="local_folder",
                options=["local_folder", "huggingface", "zip_archive", "google_drive"],
                group="Source",
            ),
            ParamSpec(
                name="data_format",
                label="Data Format",
                kind="select",
                default="media_captions",
                options=["media_captions", "referring_annotations"],
                description="How the data is organised: media files with captions (every training), or annotation tables (referring segmentation: polygons and sentences per object, read by a Segmentation Model graph).",
                group="Source",
            ),
            ParamSpec(
                name="referring_images",
                label="Images (Folder or .zip)",
                kind="string",
                default="./workspace/datasets/coco/train2014.zip",
                placeholder="./workspace/datasets/coco/train2014.zip",
                visible_when={"data_format": ["referring_annotations"]},
                description="Pictures the annotations refer to (for RefCOCO-family tables: COCO train2014), as a folder or the official zip read in place.",
                group="Source",
            ),
            ParamSpec(
                name="referring_sets",
                label="Annotation Sets",
                kind="string",
                default="refcoco,refcocoplus,refcocog",
                editor="words",
                suggestions=["refcoco", "refcocoplus", "refcocog"],
                visible_when={"data_format": ["referring_annotations"], "source_type": ["local_folder"]},
                description="Sub-folders of 'Path' to read (each holding data/<split>-*.parquet with polygons and sentences). Training reads the 'train' split; validation reads 'validation'.",
                group="Source",
            ),
            ParamSpec(
                name="source_uri",
                label="Path / Repo / URL",
                kind="string",
                default="./workspace/datasets/my_dataset",
                placeholder="./workspace/datasets/my_dataset or org/dataset",
                group="Source",
            ),
            ParamSpec(
                name="hf_split",
                label="HF Dataset Split",
                kind="string",
                default="train",
                placeholder="train",
                visible_when={"source_type": ["huggingface"]},
                group="Source",
            ),
            ParamSpec(
                name="modality",
                label="Modality",
                kind="select",
                default="mixed",
                options=["image", "video", "mixed", "text", "vlm_image_text"],
                description="Supports Image, Video, Mixed, pure Text (LLM / Plato's Key calibration), or VLM (Image + Text) datasets.",
                group="Media",
            ),
            ParamSpec(
                name="resolution",
                label="Target Resolution",
                kind="select",
                default="1024x1024",
                options=["512x512", "768x768", "1024x1024", "1344x768", "832x480 (Video)", "1280x720 (Video)", "custom"],
                group="Media",
            ),
            ParamSpec(
                name="custom_width",
                label="Custom Width (px)",
                kind="integer",
                default=1024,
                min=256,
                max=4096,
                step=32,
                visible_when={"resolution": ["custom"]},
                description="Custom target width in pixels (divisible by 32 recommended for MiniMax-H3 / Flux / LTX-2.5).",
                group="Media",
            ),
            ParamSpec(
                name="custom_height",
                label="Custom Height (px)",
                kind="integer",
                default=1024,
                min=256,
                max=4096,
                step=32,
                visible_when={"resolution": ["custom"]},
                description="Custom target height in pixels (divisible by 32 recommended for MiniMax-H3 / Flux / LTX-2.5).",
                group="Media",
            ),
            ParamSpec(
                name="num_frames",
                label="Video Frames",
                kind="integer",
                default=49,
                min=1,
                max=129,
                step=4,
                visible_when={"modality": ["video", "mixed"]},
                group="Media",
            ),
            ParamSpec(
                name="target_fps",
                label="Target FPS",
                kind="integer",
                default=24,
                min=1,
                max=60,
                visible_when={"modality": ["video", "mixed"]},
                group="Media",
            ),
            ParamSpec(
                name="caption_mode",
                label="Caption Format",
                kind="select",
                default="same_name_txt",
                options=["same_name_txt", "metadata_json", "folder_trigger", "fixed_text", "vlm_auto"],
                description="Sidecar .txt matching target filename, metadata.json/jsonl, folder trigger, or VLM auto-caption.",
                group="Captions",
            ),
            ParamSpec(
                name="caption_json_file",
                label="Metadata JSON/JSONL",
                kind="string",
                default="metadata.jsonl",
                placeholder="metadata.json or captions.jsonl",
                visible_when={"caption_mode": ["metadata_json"]},
                group="Captions",
            ),
            ParamSpec(
                name="caption_json_key",
                label="JSON Caption Key",
                kind="string",
                default="caption",
                placeholder="caption | prompt | text",
                visible_when={"caption_mode": ["metadata_json"]},
                group="Captions",
            ),
            ParamSpec(
                name="default_caption",
                label="Default Caption",
                kind="string",
                default="",
                placeholder="e.g. replace the head of the person with the one from <Picture 2>",
                description="Caption for items that have none. With Caption Format 'fixed_text', the caption of every item "
                            "(their .txt files are ignored).",
            ),
            ParamSpec(
                name="trigger_word",
                label="Trigger Word",
                kind="string",
                default="",
                visible_when={"caption_mode": ["folder_trigger"]},
                group="Captions",
            ),
            ParamSpec(
                name="dataset_task",
                label="Training Task",
                kind="select",
                default="auto",
                options=["auto", "t2i", "r2i", "t2v", "fl2v", "r2v", "v2v", "a2v"],
                description="The task picked in the dataset layout (What are you training?). It only keeps that choice shown; "
                            "the folders and the settings above decide what is loaded. Auto reads it back from them.",
                group="Guide",
            ),
            ParamSpec(
                name="guide_mode",
                label="Guide / Control Source",
                kind="select",
                default="none",
                options=["none", "same_name_folder", "multi_control_folders", "first_last_video_frames", "metadata_json_key"],
                description="How control/reference images or anchor frames are paired with each target sample (supports X control images for Edit/H3/Qwen-2.1 and First/Last frame for FL2VA).",
                group="Guide",
            ),
            ParamSpec(
                name="guide_folder",
                label="Reference Folder(s)",
                kind="string",
                default="",
                placeholder="empty = control_1, control_2... inside the dataset",
                visible_when={"guide_mode": ["same_name_folder", "multi_control_folders"]},
                description="Leave empty to use the control_1, control_2 (or ref_1, ref_2) subfolders of the dataset. For MiniMax-H3 Video, folders named guide* are guide latents on the video timeline and the others are references. Or give one folder (its subfolders count as slots) or several separated by commas. Files are paired with targets by name.",
                group="Guide",
            ),
            ParamSpec(
                name="optional_references",
                label="Optional References",
                kind="boolean",
                default=False,
                visible_when={"guide_mode": ["multi_control_folders"]},
                description="Let items skip reference folders after the first when they have no file there, so clips with "
                            "one and two people (ref_1 / ref_1 + ref_2) can share one dataset. The first folder and guide* "
                            "folders are always required.",
                group="Guide",
            ),
            ParamSpec(
                name="mask_source",
                label="Loss Mask",
                kind="select",
                default="none",
                options=["none", "mask_folder", "alpha_channel"],
                description="Optional masks that tell a Masked Loss node which part of each picture to train on "
                            "(white = train, black = ignore). Without a Masked Loss node they are not used.",
                group="Mask",
            ),
            ParamSpec(
                name="mask_folder",
                label="Mask Folder",
                kind="string",
                default="",
                placeholder="empty = the masks subfolder of the dataset",
                visible_when={"mask_source": ["mask_folder"]},
                description="Folder with one greyscale mask per target, paired by name (photo.png -> masks/photo.png "
                            "or masks/photo_mask.png). A bare name is a subfolder of the dataset.",
                group="Mask",
            ),
            ParamSpec(
                name="batch_size",
                label="Batch Size",
                kind="integer",
                default=1,
                min=1,
                max=64,
                description="Number of items processed per step.",
                group="Iteration",
            ),
            ParamSpec(
                name="iteration_mode",
                label="Iteration / Selection Mode",
                kind="select",
                default="all_once",
                options=[
                    "all_once",
                    "first_n",
                    "last_n",
                    "range_slice",
                    "random_n",
                    "fixed_count",
                    "continuous_loop",
                ],
                description="Which items are used. By default every item in the dataset. Other modes: First N, Last N, Index Range, Random N, Fixed Count from cursor, or Continuous Loop.",
                group="Iteration",
            ),
            ParamSpec(
                name="item_limit",
                label="Item Count (N)",
                kind="integer",
                default=10,
                min=1,
                max=100000,
                visible_when={"iteration_mode": ["first_n", "last_n", "range_slice", "random_n", "fixed_count"]},
                description="How many items to select/process (e.g., First 10, Last 20, Random 50).",
                group="Iteration",
            ),
            ParamSpec(
                name="start_index",
                label="Start Index (Offset)",
                kind="integer",
                default=0,
                min=0,
                max=1000000,
                visible_when={"iteration_mode": ["range_slice", "fixed_count", "continuous_loop"]},
                description="0-based starting index in the sorted folder list.",
                group="Iteration",
            ),
            ParamSpec(
                name="sort_by",
                label="Sort Order",
                kind="select",
                default="name_asc",
                options=["name_asc", "name_desc", "modified_newest", "modified_oldest", "random"],
                description="Deterministic file ordering used by First N, Last N, and Range Slice.",
                group="Iteration",
            ),
            ParamSpec(
                name="resume_cursor",
                label="Resume From Saved Loop Cursor",
                kind="boolean",
                default=False,
                description="Persist the folder iteration cursor in SQLite so each run picks up where the last one stopped. Use 'Reset Loop Cursor' below to restart from index 0.",
                group="Iteration",
            ),
            ParamSpec(
                name="allow_synthetic_demo",
                label="Allow Synthetic Dry-Run (No Dataset)",
                kind="boolean",
                default=False,
                description="Off by default: training is blocked if the local dataset folder is missing or empty. Enable only if you want to run a synthetic GPU benchmark without a real dataset.",
                group="Iteration",
            ),
            ParamSpec(
                name="preview_mode",
                label="Live Node Preview",
                kind="select",
                default="side_by_side",
                options=["side_by_side", "target_only", "guide_only", "off"],
                description="Choose what to preview inside the Dataset Loader node during training: Side-by-Side (Guide + Target), Target Only, Guide Only, or Off (lightest).",
                group="Iteration",
            ),
        ],
    )


@register_node
class DatasetAugmentNode(BaseNode):
    spec = NodeSpec(
        type="dataset_augment",
        title="Augment & Bucket",
        category="Data",
        icon="wand",
        accent="#06b6d4",
        description="Applies aspect-ratio bucketing, smart crop, flip, color jitter, and caption dropout before encoding.",
        inputs=[
            PortSpec(id="media", label="Raw Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Raw Prompts", port_type=PortType.TEXT_BATCH, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Augmented Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Augmented Prompts", port_type=PortType.TEXT_BATCH),
        ],
        params=[
            ParamSpec(
                name="crop_mode",
                label="Resize / Crop",
                kind="select",
                default="smart_center_crop",
                options=["smart_center_crop", "random_crop", "letterbox_pad"],
            ),
            ParamSpec(name="hflip_prob", label="Horizontal Flip Prob", kind="number", default=0.0, min=0.0, max=1.0, step=0.1),
            ParamSpec(name="color_jitter", label="Color Jitter", kind="number", default=0.0, min=0.0, max=0.5, step=0.05),
            ParamSpec(name="caption_dropout", label="Caption Dropout", kind="number", default=0.0, min=0.0, max=0.5, step=0.05),
            ParamSpec(name="cached_variations", label="Cached Image Variations", kind="integer", default=0, min=0, max=16,
                      description="Use a repeatable set of image augmentations that can be reused by the latent cache between runs. Zero draws a new augmentation per image each run."),
        ],
    )


@register_node
class DatasetFilterNode(BaseNode):
    spec = NodeSpec(
        type="dataset_filter",
        title="Dataset Filter",
        category="Data",
        icon="filter",
        accent="#0ea5e9",
        description="Removes low-resolution and duplicate samples; with the VLM Score input connected, also drops files below the minimum score.",
        inputs=[
            PortSpec(id="media", label="Media Stream", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Prompts", port_type=PortType.TEXT_BATCH, required=False),
            PortSpec(id="reward", label="VLM Score", port_type=PortType.REWARD, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Curated Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Curated Prompts", port_type=PortType.TEXT_BATCH),
        ],
        params=[
            ParamSpec(name="min_vlm_score", label="Min VLM Score (0-10)", kind="number", default=7.0, min=0.0, max=10.0, step=0.5),
            ParamSpec(name="min_resolution", label="Min Side (px)", kind="integer", default=512, min=256, max=4096, step=128),
            ParamSpec(name="deduplicate", label="Perceptual Deduplication", kind="boolean", default=True),
        ],
    )


@register_node
class BucketPlannerNode(BaseNode):
    spec = NodeSpec(
        type="bucket_planner",
        title="Bucket Planner (Res + Time)",
        category="Data",
        icon="grid",
        accent="#0284c7",
        description="Groups Image, Video, or Mixed samples into optimal spatial resolution buckets and temporal frame/FPS buckets (MusubiTuner / DiffusionPipe style).",
        inputs=[
            PortSpec(id="media", label="Media Stream", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Prompts", port_type=PortType.TEXT_BATCH, required=False),
            PortSpec(id="guide", label="Guide / Edit Ref", port_type=PortType.GUIDE_BATCH, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Bucketed Media", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Bucketed Prompts", port_type=PortType.TEXT_BATCH),
            PortSpec(id="guide", label="Bucketed Guide", port_type=PortType.GUIDE_BATCH),
        ],
        params=[
            ParamSpec(
                name="enable_resolution_buckets",
                label="Spatial Resolution Buckets",
                kind="boolean",
                default=True,
                description="Groups images/videos with similar aspect ratios into discrete resolution buckets to avoid distortion.",
            ),
            ParamSpec(
                name="target_resolutions",
                label="Target Area Resolutions",
                kind="string",
                default="512, 768, 1024",
                placeholder="e.g. 512, 768, 1024 or 512x512; 1024x1024",
                visible_when={"enable_resolution_buckets": [True]},
                description="Bucket areas, separated by commas or semicolons: 768 means the area of 768x768, and "
                            "1344x768 the same area as 1015x1015. The aspect of each bucket follows the picture. "
                            "Each sample goes to the largest area that fits it, unless Train at Every Resolution is on.",
            ),
            ParamSpec(
                name="multi_scale",
                label="Train at Every Resolution",
                kind="boolean",
                default=False,
                visible_when={"enable_resolution_buckets": [True]},
                description="Multi-scale training: every sample is used once per Target Area Resolution (512, 768 "
                            "and 1024 give three samples of each picture, each in its own bucket), so an epoch has "
                            "that many more steps. With Never Upscale Small Media, a picture only gets the areas it "
                            "is large enough for. Off: one bucket per sample, the largest area that fits.",
            ),
            ParamSpec(
                name="min_bucket_reso",
                label="Min Side (px)",
                kind="integer",
                default=256,
                min=128,
                max=1024,
                step=64,
                visible_when={"enable_resolution_buckets": [True]},
                description="Minimum allowed bucket width or height.",
            ),
            ParamSpec(
                name="max_bucket_reso",
                label="Max Side (px)",
                kind="integer",
                default=1536,
                min=512,
                max=2048,
                step=64,
                visible_when={"enable_resolution_buckets": [True]},
                description="Maximum allowed bucket width or height.",
            ),
            ParamSpec(
                name="bucket_step",
                label="Divisibility Step (px)",
                kind="select",
                default="32",
                options=["16", "32", "64"],
                visible_when={"enable_resolution_buckets": [True]},
                description="Resolution step size matching VAE downsample × DiT patch size (32 or 64 recommended for H3/Flux/LTX-2.5).",
            ),
            ParamSpec(
                name="max_aspect_ratio",
                label="Max Aspect Ratio",
                kind="number",
                default=2.0,
                min=1.0,
                max=4.0,
                step=0.25,
                visible_when={"enable_resolution_buckets": [True]},
                description="Clamps extreme panoramas/strips to this maximum width:height ratio.",
            ),
            ParamSpec(
                name="no_upscale",
                label="Never Upscale Small Media",
                kind="boolean",
                default=True,
                visible_when={"enable_resolution_buckets": [True]},
                description="Prevents upscaling low-resolution samples into larger buckets (avoids blurry artifacts).",
            ),
            ParamSpec(
                name="enable_temporal_buckets",
                label="Temporal / Frame Buckets",
                kind="boolean",
                default=False,
                description="Enables duration/frame-count bucketing for Video and Mixed (Image + Video) datasets.",
            ),
            ParamSpec(
                name="frame_buckets",
                label="Frame Count Buckets (4n+1)",
                kind="string",
                default="1, 17, 33, 49, 81",
                editor="numbers",
                suggestions=["1", "17", "33", "49", "81", "97", "121"],
                visible_when={"enable_temporal_buckets": [True]},
                description="Allowed temporal lengths per bucket (1 = still image; 4n+1 required by 3D Causal VAEs).",
            ),
            ParamSpec(
                name="fps_buckets",
                label="FPS Buckets",
                kind="string",
                default="16, 24",
                editor="numbers",
                suggestions=["8", "12", "16", "24", "25", "30"],
                visible_when={"enable_temporal_buckets": [True]},
                description="Target frame rates used to normalize clips of different speeds.",
            ),
            ParamSpec(
                name="multi_length",
                label="Train at Every Frame Count",
                kind="boolean",
                default=False,
                visible_when={"enable_temporal_buckets": [True]},
                description="Every video is used once per Frame Count Bucket it is long enough for (a 3 s clip at "
                            "16 fps with 17, 33, 49 gives three samples), so the model learns short and long clips "
                            "from the same video and an epoch has more steps. Off: one sample per video, the longest "
                            "count that fits (like ai-toolkit's auto frame count).",
            ),
            ParamSpec(
                name="temporal_crop_mode",
                label="Temporal Sampling Mode",
                kind="select",
                default="random_window",
                options=["random_window", "head_crop", "uniform_stride"],
                visible_when={"enable_temporal_buckets": [True]},
                description="How long videos are sliced to fit a temporal bucket.",
            ),
        ],
    )


@register_node
class VideoFrameExtractorNode(BaseNode):
    spec = NodeSpec(
        type="video_frame_extractor",
        title="Video Frame Extractor",
        category="Data",
        icon="film",
        accent="#22d3ee",
        description="Extracts sharp, deduplicated still images from video datasets (by interval, FPS, scene-change, or sharpest keyframes) for image training or dataset creation.",
        inputs=[
            PortSpec(id="media", label="Video Stream", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Video Prompts", port_type=PortType.TEXT_BATCH, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Extracted Images", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="text", label="Frame Captions", port_type=PortType.TEXT_BATCH),
        ],
        params=[
            ParamSpec(
                name="extraction_mode",
                label="Extraction Strategy",
                kind="select",
                default="sharpest_keyframes",
                options=[
                    "sharpest_keyframes",
                    "every_n_frames",
                    "fixed_fps",
                    "scene_change_detect",
                    "first_middle_last",
                ],
                description="How frames are sampled from each input video clip.",
            ),
            ParamSpec(
                name="frame_interval",
                label="Every N Frames",
                kind="integer",
                default=16,
                min=1,
                max=300,
                visible_when={"extraction_mode": ["every_n_frames"]},
                description="Extract one frame every N video frames.",
            ),
            ParamSpec(
                name="extract_fps",
                label="Extract FPS",
                kind="number",
                default=1.0,
                min=0.1,
                max=30.0,
                step=0.5,
                visible_when={"extraction_mode": ["fixed_fps"]},
                description="Frames per second to sample from each video.",
            ),
            ParamSpec(
                name="scene_threshold",
                label="Scene Cut Threshold",
                kind="number",
                default=0.35,
                min=0.05,
                max=0.95,
                step=0.05,
                visible_when={"extraction_mode": ["scene_change_detect"]},
                description="Sensitivity for detecting shot/scene transitions.",
            ),
            ParamSpec(
                name="max_frames_per_video",
                label="Max Frames / Video",
                kind="integer",
                default=8,
                min=1,
                max=200,
                description="Caps extracted images per video clip to avoid dataset imbalance.",
            ),
            ParamSpec(
                name="drop_blurry_frames",
                label="Drop Blurry / Motion-Blur",
                kind="boolean",
                default=True,
                description="Uses Laplacian variance sharpness filtering to skip blurry transition frames.",
            ),
            ParamSpec(
                name="dedup_similar_frames",
                label="Deduplicate Near-Identical",
                kind="boolean",
                default=True,
                description="Removes nearly identical consecutive frames via perceptual hashing.",
            ),
        ],
    )


@register_node
class SaveToDiskNode(BaseNode):
    spec = NodeSpec(
        type="save_to_disk",
        title="Save to Disk (Media / JSON)",
        category="Data",
        icon="save",
        accent="#10b981",
        description="Exports processed Images, Videos, sidecar .txt Captions, Metadata JSON/JSONL, or Any Probe data cleanly to disk for building reusable datasets.",
        inputs=[
            PortSpec(id="media", label="Media (Img/Vid)", port_type=PortType.MEDIA_BATCH, required=False),
            PortSpec(id="text", label="Captions / Text", port_type=PortType.TEXT_BATCH, required=False),
            PortSpec(id="data", label="Any Data / JSON", port_type=PortType.ANY, required=False),
        ],
        outputs=[
            PortSpec(id="passthrough", label="Passthrough", port_type=PortType.ANY, required=False),
        ],
        params=[
            ParamSpec(
                name="output_dir",
                label="Output Directory",
                kind="string",
                default="./workspace/datasets/exported_dataset",
                placeholder="./workspace/datasets/my_export",
                description="Folder where exported media, captions, or JSON files will be written.",
            ),
            ParamSpec(
                name="save_format",
                label="Export Format",
                kind="select",
                default="images_and_txt",
                options=[
                    "images_and_txt",
                    "video_mp4_and_txt",
                    "metadata_jsonl",
                    "metadata_json",
                    "raw_text_only",
                    "auto_by_input",
                ],
                description="Choose how media and annotations are serialized to disk.",
            ),
            ParamSpec(
                name="image_ext",
                label="Image Format",
                kind="select",
                default="png",
                options=["png", "webp", "jpg"],
                visible_when={"save_format": ["images_and_txt", "auto_by_input"]},
                description="Image codec/extension for saved frames.",
            ),
            ParamSpec(
                name="video_fps",
                label="Export Video FPS",
                kind="integer",
                default=24,
                min=1,
                max=60,
                visible_when={"save_format": ["video_mp4_and_txt"]},
                description="Frame rate for exported MP4 video clips.",
            ),
            ParamSpec(
                name="json_filename",
                label="JSON / JSONL Filename",
                kind="string",
                default="metadata.jsonl",
                visible_when={"save_format": ["metadata_jsonl", "metadata_json"]},
                description="Name of the manifest file created inside Output Directory.",
            ),
            ParamSpec(
                name="filename_prefix",
                label="Filename Prefix",
                kind="string",
                default="sample_",
                description="Prefix for sequentially numbered exported files (e.g. sample_0001.png + sample_0001.txt).",
            ),
            ParamSpec(
                name="overwrite_existing",
                label="Overwrite Existing",
                kind="boolean",
                default=False,
                description="Whether to overwrite files with the same name if already present.",
            ),
        ],
    )


@register_node
class LatentCacheNode(BaseNode):
    spec = NodeSpec(
        type="latent_cache",
        title="Latent & Embed Cache",
        category="Data",
        icon="harddrive",
        accent="#6366f1",
        description="Caches pre-encoded VAE latents and text embeddings to disk (.safetensors) for fast zero-overhead epochs.",
        inputs=[
            PortSpec(id="latent", label="Encoded Latent", port_type=PortType.LATENT),
            PortSpec(id="conditioning", label="Text Cond", port_type=PortType.CONDITIONING, required=False),
        ],
        outputs=[
            PortSpec(id="latent", label="Cached Latent", port_type=PortType.LATENT),
            PortSpec(id="conditioning", label="Cached Cond", port_type=PortType.CONDITIONING),
        ],
        params=[
            ParamSpec(name="cache_dir", label="Cache Directory", kind="string", default="./workspace/cache/latents"),
            ParamSpec(name="storage_dtype", label="Cache Dtype", kind="select", default="bf16", options=["bf16", "fp16", "fp8"]),
            ParamSpec(name="reuse_existing", label="Reuse Disk Cache", kind="boolean", default=True),
            ParamSpec(
                name="barrier_before_train",
                label="Finish Cache & Unload Encoders Before DiT",
                kind="boolean",
                default=True,
                description="Runs a strict Phase-1 barrier: encodes & caches 100% of latents + text embeddings to disk and frees VAE/Text Encoder VRAM before loading the DiT backbone.",
            ),
            ParamSpec(
                name="cache_only",
                label="Cache-Only Mode (Stop After Caching)",
                kind="boolean",
                default=False,
                description="When enabled, builds the disk cache and stops cleanly without loading the DiT or running training steps.",
            ),
        ],
    )


@register_node
class LoadImageNode(BaseNode):
    spec = NodeSpec(
        type="load_image",
        title="Load Image",
        category="Data",
        icon="image",
        accent="#38bdf8",
        description="Loads a single image file (with optional inline caption or paired .txt) for quick testing, Guide/Edit reference, VLM inspection, or single-image pipelines without creating a dataset folder.",
        inputs=[],
        outputs=[
            PortSpec(id="media", label="Image", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="guide", label="Guide / Ref", port_type=PortType.GUIDE_BATCH),
            PortSpec(id="text", label="Caption / Prompt", port_type=PortType.TEXT_BATCH),
        ],
        params=[
            ParamSpec(
                name="image_path",
                label="Image File Path",
                kind="string",
                default="",
                placeholder="./workspace/datasets/sample.png",
                description="Pick or upload any image file (.png, .jpg, .webp) from your workspace.",
            ),
            ParamSpec(
                name="caption",
                label="Caption / Prompt (Optional)",
                kind="code",
                default="",
                placeholder="Optional prompt or caption (if blank, reads matching .txt sidecar if present)",
                description="Inline prompt for this image. Leave blank to automatically use a paired .txt file if one exists.",
            ),
            ParamSpec(
                name="resolution",
                label="Resize / Target",
                kind="select",
                default="native",
                options=["native", "512x512", "768x768", "1024x1024", "1536x1536", "2048x2048"],
            ),
        ],
    )


@register_node
class LoadVideoNode(BaseNode):
    spec = NodeSpec(
        type="load_video",
        title="Load Video",
        category="Data",
        icon="film",
        accent="#22d3ee",
        description="Loads a single video clip (.mp4, .webm, .mov) for quick testing, Video Frame Extraction, VLM captioning, or video-to-video pipelines without needing a full dataset folder.",
        inputs=[],
        outputs=[
            PortSpec(id="media", label="Video Clip", port_type=PortType.MEDIA_BATCH),
            PortSpec(id="guide", label="Guide Video", port_type=PortType.GUIDE_BATCH),
            PortSpec(id="text", label="Caption / Prompt", port_type=PortType.TEXT_BATCH),
        ],
        params=[
            ParamSpec(
                name="video_path",
                label="Video File Path",
                kind="string",
                default="",
                placeholder="./workspace/datasets/clip.mp4",
                description="Pick or upload a single video file (.mp4, .webm, .mov) from your workspace.",
            ),
            ParamSpec(
                name="caption",
                label="Caption / Prompt (Optional)",
                kind="code",
                default="",
                placeholder="Optional video description (or reads matching .txt sidecar)",
            ),
        ],
    )


@register_node
class LoadTextNode(BaseNode):
    spec = NodeSpec(
        type="load_text",
        title="Load Text / Prompt",
        category="Data",
        icon="file-text",
        accent="#a78bfa",
        description="Provides inline text/prompts (1 per line) or loads a .txt / .json / .jsonl file directly into Text Encoder, VLM Critic, Plato's Key, or Data Preview.",
        inputs=[],
        outputs=[
            PortSpec(id="text", label="Text / Prompts", port_type=PortType.TEXT_BATCH),
        ],
        params=[
            ParamSpec(
                name="text_source",
                label="Source",
                kind="select",
                default="inline_text",
                options=["inline_text", "file_path"],
            ),
            ParamSpec(
                name="text_content",
                label="Text / Prompts",
                kind="code",
                default="",
                placeholder="Enter a prompt or multiple lines of text...",
                visible_when={"text_source": ["inline_text"]},
            ),
            ParamSpec(
                name="file_path",
                label="Text File Path",
                kind="string",
                default="",
                placeholder="./workspace/datasets/prompts.txt",
                visible_when={"text_source": ["file_path"]},
                description="Pick a .txt, .json, .jsonl, or .md file from your workspace.",
            ),
        ],
    )


@register_node
class OpenWorldGroundingDatasetNode(BaseNode):
    spec = NodeSpec(
        type="openworld_grounding_dataset",
        title="Open-World Grounding Dataset",
        category="Dataset",
        icon="database",
        accent="#10b981",
        description="Loads or builds an open-world multilingual referring-expression segmentation dataset (Hugging Face Parquet, local JSON manifest, or streamed RefCOCO+/RefCOCOg/RefCOCO with VLM translation) for SuperSAM / Plato's Key spatial grounding.",
        inputs=[
            PortSpec(id="vlm", label="Translator VLM (Opt.)", port_type=PortType.CONDITIONING, required=False),
        ],
        outputs=[
            PortSpec(id="media", label="Grounding Dataset", port_type=PortType.MEDIA_BATCH),
        ],
        params=[
            ParamSpec(
                name="source_mode",
                label="Dataset Source Mode",
                kind="select",
                default="hf_parquet",
                options=["hf_parquet", "local_json", "build_refcoco"],
                description="Choose whether to load a pre-built Hugging Face Parquet dataset, a local v12_openworld_dataset.json file, or stream and build a fresh multilingual dataset from RefCOCO+/RefCOCOg/RefCOCO.",
            ),
            ParamSpec(
                name="dataset_repo_or_path",
                label="HF Repo or Local JSON",
                kind="string",
                default="Alissonerdx/SuperSAM-v12-dataset",
                placeholder="Alissonerdx/SuperSAM-v12-dataset or ./workspace/datasets/openworld_v12/v12_openworld_dataset.json",
                visible_when={"source_mode": ["hf_parquet", "local_json"]},
                description="Hugging Face dataset repository ID (Parquet with embedded images) or path to a local v12_openworld_dataset.json manifest.",
            ),
            ParamSpec(
                name="languages",
                label="Enabled Languages",
                kind="string",
                default="en,pt,es,zh,ja",
                editor="words",
                suggestions=["en", "pt", "es", "zh", "ja"],
                description="Comma-separated language codes sampled during open-world spatial grounding training (en, pt, es, zh, ja).",
            ),
            ParamSpec(
                name="max_samples",
                label="Max Samples (0 = All)",
                kind="integer",
                default=0,
                min=0,
                max=200000,
                description="Optional cap on loaded referring-expression pairs (0 loads the entire dataset).",
            ),
            ParamSpec(
                name="translate_count",
                label="Multilingual Translations",
                kind="integer",
                default=2400,
                min=0,
                max=50000,
                visible_when={"source_mode": ["build_refcoco"]},
                description="Number of open-world RefCOCO+/RefCOCOg expressions translated into PT/ES/ZH/JA using the connected Translator VLM (0 skips translation).",
            ),
            ParamSpec(
                name="output_dir",
                label="Build Output Folder",
                kind="string",
                default="./workspace/datasets/openworld_v12",
                visible_when={"source_mode": ["build_refcoco"]},
                description="Workspace folder where images and v12_openworld_dataset.json are written when building from RefCOCO.",
            ),
        ],
    )
