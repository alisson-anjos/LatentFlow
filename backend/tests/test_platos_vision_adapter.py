from types import SimpleNamespace

import torch
from PIL import Image

from latentflow.models.qwen3_vl.config import VisionConfig
from latentflow.models.qwen3_vl.vision import VisionTower
from latentflow.training.platos_vision_adapter import train_vision_adapter, visual_features


def test_native_vision_lora_updates_and_exports_visual_module_names():
    torch.manual_seed(9)
    tower = VisionTower(VisionConfig(hidden_size=16, intermediate_size=32, depth=2, num_heads=2,
                                    out_hidden_size=8, positions=16, deepstack=())).eval()
    image = Image.new("RGB", (64, 64), (180, 90, 30))
    with torch.no_grad():
        features = visual_features(tower, image, torch.device("cpu"), 4096)
    key = SimpleNamespace(R=torch.randn(8, 6), scale=torch.ones(1), donor_mean=torch.zeros(8),
                          target_mean=torch.zeros(6), metadata={})
    targets = [torch.randn(features.shape[0], 6)]
    pairs = train_vision_adapter(tower, [image], targets, key, device=torch.device("cpu"),
                                 steps=3, rank=2, alpha=2, learning_rate=.001, max_pixels=4096)
    assert pairs and all(name.startswith("visual.blocks.") for name in pairs)
    assert any(torch.count_nonzero(up) for down, up in pairs.values())
    assert key.metadata["vision_adapter_steps"] == "3"
