from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from latentflow.models.common.weights import load_vae, vae_weight_files
from latentflow.models.common.vae_source import training_vae_params
from latentflow.models.ideogram4 import weights as ideo
from latentflow.models.z_image import weights as zimage


@pytest.mark.parametrize("prefix", ["", "first_stage_model.", "model.first_stage_model.", "vae.", "video_vae."])
def test_wrapped_vae(tmp_path, prefix):
    folder = tmp_path / "vae"
    folder.mkdir()
    data = {prefix + "weight": torch.ones(3, 2)}
    if prefix:
        data["model.diffusion_model.weight"] = torch.zeros(1)
    save_file(data, folder / "weights.safetensors")
    files = vae_weight_files(str(tmp_path), lambda: pytest.fail("unexpected download"))
    model = load_vae(lambda: nn.Linear(2, 3, bias=False), files, torch.device("cpu"), torch.float32)
    assert model.weight.sum() == 6


def test_training_uses_connected_vae(tmp_path):
    from latentflow.core.types import GraphNode, GraphEdge

    nodes = {key: GraphNode(id=key, type=kind, params={"vae_repo_or_path": key + ".safetensors"})
             for key, kind in [("loose","vae_encoder"), ("chosen","vae_encoder"),
                               ("cache","latent_cache"), ("dit","dit_model")]}
    edges = [GraphEdge(id=a, source=a, target=b, source_handle="latent", target_handle="latent")
             for a, b in [("chosen","cache"), ("cache","dit")]]
    params = training_vae_params(SimpleNamespace(nodes_by_id=nodes, edges=edges), {}, tmp_path / "workspace")
    assert params["sampling_vae_path"] == str(tmp_path / "chosen.safetensors")


@pytest.mark.parametrize("cls,name", [(ideo.Ideogram4Files,"Ideogram4Transformer2DModel"),
                                      (ideo.Ideogram4_6Files,"Ideogram4_6Transformer2DModel")])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_ideogram_per_channel_scales(tmp_path, monkeypatch, cls, name, dtype):
    path = tmp_path / "model.safetensors"
    key = "model.diffusion_model.0."
    save_file({key+"weight": torch.ones(3, 4).to(dtype), key+"weight_scale": torch.arange(1.,4.)}, path)
    monkeypatch.setattr(ideo, name, lambda: nn.Sequential(nn.Linear(4,3,bias=False)))
    files = cls(dict(model_source="local_safetensors_or_folder", local_model_path=path))
    model = files.transformer(torch.device("cpu"),torch.float32)
    torch.testing.assert_close(model[0].weight,torch.arange(1.,4.)[:,None].expand(3,4))


def test_z_image_streamed_qkv(tmp_path, monkeypatch):
    def factory():
        layer = nn.Module()
        layer.attention = nn.ModuleDict({"to_"+s:nn.Linear(2,2,bias=False) for s in "qkv"})
        return nn.Sequential(layer)
    path = tmp_path / "model.safetensors"
    weights = torch.arange(12.).reshape(6,2)
    save_file({"model.diffusion_model.0.attention.qkv.weight":weights},path)
    monkeypatch.setattr(zimage,"ZImageTransformer",factory)
    model = zimage.ZImageFiles(dict(model_source="local_safetensors_or_folder",local_model_path=path))
    attention = model.transformer(torch.device("cpu"), torch.float32)[0].attention
    torch.testing.assert_close(torch.cat([attention["to_"+s].weight for s in "qkv"]),weights)


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model.", "diffusion_model."])
def test_h3_and_ltx_int8_metadata(tmp_path, monkeypatch, prefix):
    import json
    from latentflow.models.minimax_h3 import image_weights, video_weights
    from latentflow.models.ltx2 import weights as ltx

    def tiny():
        return nn.Sequential(nn.Linear(4, 3, bias=False))

    path = tmp_path / "weights.safetensors"
    key = prefix + "0"
    metadata = {"layers": {key: {"format": "int8_tensorwise"}}}
    save_file({key+".weight": torch.ones(3, 4, dtype=torch.int8), key+".weight_scale": torch.ones(3,1)},
              path, metadata={"_quantization_metadata":json.dumps(metadata)})
    monkeypatch.setattr(image_weights, "ImageTransformer", tiny)
    monkeypatch.setattr(video_weights, "VideoTransformer", tiny)
    monkeypatch.setattr(ltx, "LtxTransformer", tiny)
    params = dict(model_source="local_safetensors_or_folder", local_model_path=path)
    for loader in (image_weights.H3ImageFiles(params), video_weights.H3VideoFiles(params, "ref2va"), ltx.LtxFiles(params)):
        model = loader.transformer(torch.device("cpu"), torch.float32)
        assert torch.equal(model[0].stored, torch.ones(3, 4, dtype=torch.int8))
