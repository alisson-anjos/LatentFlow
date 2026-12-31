"""Where the frozen MAGI-2 weights come from: a W4A8, QTIP or EntroPack checkpoint (one file or a folder of shards)."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from latentflow.models.common.convrot import rotate_groups
from latentflow.models.common.entropack import EntroPackSlabReader, is_entropack_path
from latentflow.models.common.qtip import FORMATS as QTIP, dequantize_qtip_rotated
from latentflow.models.common.w4a8 import BITS_BY_FORMAT, PreadSafetensors, dequantize_w4a8_rotated
from latentflow.models.magi2.config import Magi2Config

REPO = "Alissonerdx/MAGI-2-ComfyUI"
SLAB = ".ep_slab_"
EXPERTS = (".W_gate_up", ".W_down")
#: the versions that can be trained: the folders ``<name>_sharded`` of the repository, and their size in GB
VERSIONS = {
    "w4a8": 275,
    "entropack_perexpert_3.4b": 217,
    "entropack_perexpert_3b": 193,
    "entropack_perexpert_2.2b": 147,
    "entropack_perexpert_1.8b": 124,
    "entropack_3.4b": 213,
    "entropack_3b": 190,
    "entropack_2.3b": 149,
    "qtip_2bit": 137,
    "entropack_2b": 131,
    "entropack_1.7b": 114,
    "qtip_15_mix": 113,
}
#: the same versions as one file
SINGLE_FILES = {name: f"magi2_{name}.safetensors" if name.startswith("qtip") else f"{name}_unified.safetensors" for name in VERSIONS}
SINGLE_FILES["w4a8"] = "magi2_w4a8_int.safetensors"


class _EntroPackExperts:
    rotate = None

    def __init__(self, source: "EntroPackWeights", index: int, device: torch.device) -> None:
        self.source, self.device, self.group = source, device, source.reader.chunk_experts
        self.prefix = f"block.layers.{index}.mlp.moe_mlp"
        self.waiting: deque[int] = deque()
        self.reads: dict[int, list[Future]] = {}

    def keys(self, group: int) -> list[str]:
        return [f"{self.prefix}{part}{SLAB}{group:03d}" for part in EXPERTS]

    def _read_ahead(self) -> None:
        while self.waiting and len(self.reads) < 6:
            group = self.waiting.popleft()
            self.reads[group] = [self.source.pool.submit(self.source.reader.read_raw_cpu, key) for key in self.keys(group)]

    def expect(self, groups: list[int]) -> None:
        self.waiting = deque(groups)
        self._read_ahead()

    def load(self, group: int) -> tuple[Tensor, Tensor]:
        reads, reader = self.reads.pop(group, None), self.source.reader
        self._read_ahead()
        gate_up, down = (reader.decompress_blob(key, reads[i].result() if reads else reader.read_raw_cpu(key), self.device)
                         for i, key in enumerate(self.keys(group)))
        cfg = self.source.cfg
        width = cfg.routed_size // cfg.num_moe_heads
        return gate_up.view(self.group, -1, width), down.view(self.group, width, -1)


class EntroPackWeights:
    kind = "entropack"

    def __init__(self, path: Path, cfg: Magi2Config, device: torch.device, ram_cache_gb: float = 0.0, vram_cache_gb: float = 0.0) -> None:
        self.cfg, self.reader = cfg, EntroPackSlabReader(path, device, ram_cache_gb=ram_cache_gb, vram_cache_gb=vram_cache_gb)
        self.pool = ThreadPoolExecutor(8, thread_name_prefix="magi2-read")

    def names(self) -> list[str]:
        return sorted({key.split(SLAB, 1)[0] for key in self.reader.keys()})

    def tensor(self, name: str, device: torch.device) -> Tensor:
        if name in self.reader:
            return self.reader.read_raw_cpu(name).to(device)
        return self.reader.load_slab_tensor(f"{name}{SLAB}000", device, is_non_moe=True)

    def experts(self, index: int, device: torch.device) -> _EntroPackExperts:
        return _EntroPackExperts(self, index, device)

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.reader.close()


class _PackedExperts:
    group = 64

    def __init__(self, source: "PackedWeights", index: int, device: torch.device) -> None:
        self.source, self.device = source, device
        self.prefix = f"block.layers.{index}.mlp.moe_mlp"
        size = int(source.markers.get(self.prefix + EXPERTS[0], {}).get("convrot_groupsize", 0))
        self.rotate = (lambda x: rotate_groups(x.float(), size).to(x.dtype)) if size else None

    def expect(self, groups: list[int]) -> None:
        """The file is memory mapped: the system keeps what fits."""

    def load(self, group: int) -> tuple[Tensor, Tensor]:
        gate_up, down = (self.source.rows(self.prefix + part, group * self.group, (group + 1) * self.group, self.device)
                         for part in EXPERTS)
        return gate_up, down


class PackedWeights:
    """W4A8 and QTIP (ConvRot) as the ComfyUI node reads them; tensors without a quantization marker are taken as they are."""

    def __init__(self, path: Path) -> None:
        self.reader = PreadSafetensors(path)
        self.markers: dict[str, dict[str, Any]] = {}
        parts = set()
        for key in self.reader.keys():
            if key.endswith(".comfy_quant"):
                name = key.removesuffix(".comfy_quant")
                self.markers[name] = self.reader.read_quant_marker(name) or {}
                parts.update(f"{name}.{part}" for part in ("weight", "weight_scale", "weight_s_rel", "weight_s_channel", "weight_codebook", "weight_codebook_qtip", "comfy_quant"))
        unknown = {m.get("format") for m in self.markers.values()} - {*BITS_BY_FORMAT, *QTIP, "int8_tensorwise"}
        if unknown:
            raise RuntimeError(f"{path.name}: this version of MAGI-2 ('{sorted(map(str, unknown))[0]}') cannot be used for training. "
                               "Choose a W4A8, QTIP or EntroPack version.")
        self.kind = "qtip" if any(m.get("format") in QTIP for m in self.markers.values()) else "w4a8"
        self.plain = [key for key in self.reader.keys() if key not in parts]

    def names(self) -> list[str]:
        return self.plain + [name if name.endswith(EXPERTS) else f"{name}.weight" for name in self.markers]

    def rows(self, name: str, first: int, last: int, device: torch.device) -> Tensor:
        """Some rows of a tensor, in the rotated basis when it is a quantized one."""
        marker = self.markers.get(name)
        if marker is None:
            last = min(last, self.reader.tensor_info(name)["shape"][0])
            return self.reader.read_slice0_range(name, first, last, device).to(torch.bfloat16)
        last = min(last, self.reader.tensor_info(f"{name}.weight")["shape"][0])
        if marker["format"] == "int8_tensorwise":
            data = self.reader.read_slice0_range(f"{name}.weight", first, last, device)
            scale_info = self.reader.tensor_info(f"{name}.weight_scale")
            if scale_info["shape"] and scale_info["shape"][0] == self.reader.tensor_info(f"{name}.weight")["shape"][0]:
                scale = self.reader.read_slice0_range(f"{name}.weight_scale", first, last, device)
            else:
                scale = self.reader.read_tensor(f"{name}.weight_scale", device)
            return (data.float() * scale.float()).to(torch.bfloat16)
        data, relative, channel = (self.reader.read_slice0_range(f"{name}.{part}", first, last, device)
                                   for part in ("weight", "weight_s_rel", "weight_s_channel"))
        if marker["format"] in QTIP:
            return dequantize_qtip_rotated(data, relative, channel, self.reader.read_tensor(f"{name}.weight_codebook_qtip", device),
                                           int(marker.get("group_size", 64)), marker["format"])
        book = f"{name}.weight_codebook"
        return dequantize_w4a8_rotated(data, relative, channel, self.reader.read_tensor(book, device) if book in self.reader else None,
                                       group_size=int(marker.get("group_size", 16)), bits=BITS_BY_FORMAT[marker["format"]])

    def tensor(self, name: str, device: torch.device) -> Tensor:
        marker = self.markers.get(name.removesuffix(".weight"))
        if marker is None:
            return self.reader.read_tensor(name, device)
        packed = name.removesuffix(".weight")
        turned = self.rows(packed, 0, self.reader.tensor_info(f"{packed}.weight")["shape"][0], device)
        size = int(marker.get("convrot_groupsize", 0))
        return rotate_groups(turned.float(), size).to(turned.dtype) if size else turned

    def experts(self, index: int, device: torch.device) -> _PackedExperts:
        return _PackedExperts(self, index, device)

    def close(self) -> None:
        self.reader.close()


RAM_RESERVE_GB = 14  # for the system, the saved layer inputs and the training itself


def free_ram_gb() -> float:
    """RAM that this process may still use, also inside a container with a limit."""
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        free = next(int(line.split()[1]) for line in lines if line.startswith("MemAvailable")) / 1024**2
    except (OSError, StopIteration):
        return 0.0
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        used = int(Path("/sys/fs/cgroup/memory.current").read_text())
        stats = dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
        if limit.isdigit():  # what the system only keeps of read files can be given back
            free = min(free, (int(limit) - used + int(stats.get("inactive_file", 0))) / 1024**3)
    except (OSError, ValueError):
        pass
    return free


def open_weights(path: Path, cfg: Magi2Config, device: torch.device, ram_cache_gb: float = 0.0,
                 vram_cache_gb: float = 0.0) -> EntroPackWeights | PackedWeights:
    if ram_cache_gb <= 0:
        ram_cache_gb = max(0.0, free_ram_gb() - RAM_RESERVE_GB)
    return EntroPackWeights(path, cfg, device, ram_cache_gb, vram_cache_gb) if is_entropack_path(path) else PackedWeights(path)


class Magi2Files:
    """The files that the Generative Backbone node points to."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def transformer_path(self) -> Path:
        names = ["model_path", "local_path"]
        if self.params.get("model_source") == "local_safetensors_or_folder":
            names.insert(0, "local_model_path")
        chosen = next((str(self.params[n]).strip() for n in names if str(self.params.get(n) or "").strip()), "")
        if chosen:
            from latentflow.training.trainer import WORKSPACE

            for path in (Path(chosen).expanduser(), WORKSPACE.parent / chosen):
                if path.exists():
                    return path.resolve()
            raise FileNotFoundError(f"MAGI-2 weights not found: '{chosen}' does not exist. On the Generative Backbone, choose the folder "
                                    f"or file of a W4A8, QTIP or EntroPack version from https://huggingface.co/{REPO}.")
        return self._published(str(self.params.get("magi2_version") or "w4a8"))

    def _published(self, version: str) -> Path:
        """A version by its name: from the workspace, the model locations, or a download."""
        from latentflow.core import model_file_map
        from latentflow.models.common.downloads import fetch_folder
        from latentflow.training.trainer import WORKSPACE

        if version not in VERSIONS:
            raise ValueError(f"MAGI-2 Version: '{version}' is not one of {', '.join(VERSIONS)}.")
        home, single = WORKSPACE / "models" / "MAGI-2", SINGLE_FILES[version]
        if any((home / f"{version}_sharded").glob("*.safetensors")):
            return (home / f"{version}_sharded").resolve()
        mapped = model_file_map.read_map().get(REPO, {}).get(single)
        for file in (home / single, Path(mapped) if mapped else None):
            if file is not None and file.is_file():
                return file.resolve()
        return fetch_folder(REPO, [f"{version}_sharded/*"]) / f"{version}_sharded"

    def config(self) -> Magi2Config:
        given = self.params.get("magi2_config")
        if isinstance(given, Magi2Config):
            return given
        if isinstance(given, dict):
            return Magi2Config.of(given)
        path = str(self.params.get("config_path") or "")
        return Magi2Config.read(path) if path and Path(path).is_file() else Magi2Config()

    def encoder_paths(self) -> tuple[Path, Path, Path]:
        """The video encoder, the sound encoder and the scale of the sound latents."""
        from latentflow.models.common.downloads import fetch_file

        chosen = str(self.params.get("sampling_vae_path") or "")
        video = Path(chosen) if chosen else fetch_file("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth")
        if not video.is_file():
            raise FileNotFoundError(f"VAE Encoder: '{video}' is not a file. MAGI-2 needs Wan2.2_VAE.pth here, or an empty field to download it.")
        return (video, fetch_file("earlab/EAR_VAE", "pretrained_weight/ear_vae_44k.pyt"), fetch_file(REPO, "audio_latent_stats.safetensors"))
