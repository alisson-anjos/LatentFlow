import json

from torch import nn

from latentflow.models.common.lora import inject_lora, save_lora
from latentflow.training.checkpoint_metadata import checkpoint_metadata
from latentflow.training.config import TrainConfig
from latentflow.training.resume import find_resume_point


def test_metadata_allows_resume_after_checkpoint_is_renamed(tmp_path):
    config = TrainConfig(100, 0.001, "mse(pred,target)", tmp_path, "lora", 0, 0, 1, 2, True, 512, "")
    config.optimizer = {"optimizer_type": "AdamW", "api_key": "secret"}
    metadata = checkpoint_metadata(config, 27, "test")
    assert "secret" not in json.dumps(metadata)
    assert json.loads(metadata["latentflow_training_config"])["grad_accum"] == 2
    model = nn.Sequential(nn.Linear(4, 4))
    inject_lora(model, ["0"], 2, 2)
    model._latentflow_metadata = metadata
    path = tmp_path / "renamed.safetensors"
    save_lora(model, path)
    point = find_resume_point(path)
    assert point.step == 27 and point.optimizer_state is None


def test_optional_metadata_can_be_disabled(tmp_path):
    config = TrainConfig(100, 0.001, "mse(pred,target)", tmp_path, "lora", 0, 0, 1, 2, True, 512, "")
    assert checkpoint_metadata(config, 27, "test", False) == {"trainer": "LatentFlow", "base_model": "test"}
