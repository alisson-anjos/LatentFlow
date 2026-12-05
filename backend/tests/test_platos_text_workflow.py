import asyncio
import json

import torch
from safetensors.torch import save_file

from latentflow.core import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.runner import TrainingManager


def test_token_adapter_runs_through_studio_and_reports_alignment(tmp_path, monkeypatch):
    folder = tmp_path / "targets"
    folder.mkdir()
    rows = [{"prompt": "Fit <Picture 1>", "tensor": "fit", "offsets": [[0, 3]], "split": "fit"},
            {"prompt": "Validate <Subject 2>", "tensor": "val", "offsets": [[0, 8]], "split": "validation"}]
    (folder / "prompts.json").write_text(json.dumps(rows))
    save_file({"fit": torch.ones(1, 2), "val": torch.ones(1, 2)}, str(folder / "targets.safetensors"))
    base = tmp_path / "base.safetensors"
    base.touch()
    output = tmp_path / "output.safetensors"

    def train(source, key, destination, prompts, states, offsets, **options):
        assert source == "Qwen/test" and key == base
        assert prompts == [r["prompt"] for r in rows] and options["validation_count"] == 1
        assert options["contrastive_weight"] > 0
        options["on_step"](1, 0.4)
        options["on_validation"](1, 0.3, {"contrastive": {"accuracy": 1.0, "pairs": 2, "mean_margin": 0.3}})
        options["on_alignment"](1, 0.3, [{"label": "picture_1", "cos": 0.9}])
        save_file({"R": torch.ones(1, 1)}, str(destination))
        return {}

    monkeypatch.setattr("latentflow.training.platos_quantized_text_adapter.train_quantized_text_adapter", train)
    graph = GraphPayload(name="PK token adapter test", tab_id="pk_token", modality="text", nodes=[
        GraphNode(id="donor", type="text_encoder", params={"model_repo_or_path": "Qwen/test"}),
        GraphNode(id="pk", type="platos_key", params={"export_variant": "pk_lora_token",
                  "text_base_key_path": str(base), "text_targets_folder": str(folder),
                  "output_path": str(output), "text_adapter_steps": 1}),
    ], edges=[
        GraphEdge(id="e", source="donor", source_handle="conditioning", target="pk", target_handle="donor_encoder"),
    ])
    manager = TrainingManager()

    async def run():
        await manager.start(GraphCompiler.compile(graph), tab_id=graph.tab_id)
        session = manager._sessions[graph.tab_id]
        await session.task
        assert session.status == "completed", [log["message"] for log in session.logs]
        assert session.metrics[-1]["alignment_points"][0]["label"] == "picture_1"

    asyncio.run(run())
    assert output.is_file()
