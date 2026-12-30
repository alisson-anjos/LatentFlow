"""MAGI-2 LoRA training on videos, sound and pictures: encoders, QTIP weights, versions, and the template run for real."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

import latentflow.nodes  # noqa: F401  (registers the node specs)
from latentflow.core.compiler import GraphCompiler
from latentflow.core.database import init_db
from latentflow.core.setup_check import setup_issues
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.model_tools.grids import ComfyQtipTcq
from latentflow.models.common.qtip import dequantize_qtip_rotated
from latentflow.models.magi2 import Magi2Config, Magi2Transformer
from latentflow.models.magi2 import weights as weights_mod
from latentflow.models.magi2.sequence import latent_lengths, sound_rows
from latentflow.models.magi2.sound_vae import SoundEncoder, _plain
from latentflow.models.magi2.video_vae import VideoEncoder
from latentflow.models.magi2.weights import VERSIONS, Magi2Files, open_weights
from latentflow.training import trainer as trainer_mod
from latentflow.training.backends import magi2 as backend_mod
from latentflow.training.backends.magi2 import Magi2Backend
from test_dmd2 import TINY, tiny  # noqa: F401  (the tiny checkpoint fixture)
from test_magi2_model import SMALL, loaded, random_weights, sample

CPU = torch.device("cpu")
GOLDEN = Path(__file__).parent / "fixtures" / "magi2_encoders_golden.safetensors"
TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "54_magi2_lora.json"


@pytest.fixture(scope="module")
def golden() -> dict[str, torch.Tensor]:
    """Weights, inputs and outputs of small versions of MAGI-2-ComfyUI's encoders, and of its QTIP decoders."""
    return load_file(str(GOLDEN))


def video_encoder(golden) -> VideoEncoder:
    model = VideoEncoder(dim=8, channels=4).eval()
    model.load_state_dict({k.removeprefix("video."): v.float() for k, v in golden.items() if k.startswith("video.")})
    return model


def sound_encoder(golden, latent: int = 4) -> SoundEncoder:
    model = SoundEncoder(channels=4, latent=latent).eval()
    model.load_state_dict(_plain({k.removeprefix("sound."): v.float() for k, v in golden.items() if k.startswith("sound.")}))
    return model


# --- the same numbers as the node -----------------------------------------------------------------------------------

def test_encoders_give_the_numbers_of_the_node(golden) -> None:
    video, sound = video_encoder(golden), sound_encoder(golden)
    for _ in range(2):  # nothing is left over from the clip before
        assert torch.allclose(video(golden["in.video"]), golden["out.video"], atol=1e-4)
    assert torch.allclose(sound(golden["in.sound"]), golden["out.sound"], atol=1e-4)


@pytest.mark.parametrize("kind", ["2bit", "15bit"])
def test_qtip_gives_the_numbers_of_the_node(golden, kind) -> None:
    data, relative, channel, book, want = (golden[f"qtip.{kind}.{part}"] for part in ("data", "rel", "chan", "book", "out"))
    got = dequantize_qtip_rotated(data, relative, channel, book, 64, f"qtip_tcq_{kind}")
    assert torch.equal(got, want.bfloat16())


def test_qtip_weights_run_the_model(tmp_path) -> None:
    pytest.importorskip("comfy_kitchen")
    cfg, packed, fmt = Magi2Config(**SMALL), {}, ComfyQtipTcq()
    plain = random_weights(cfg)
    save_file(plain, str(tmp_path / "plain.safetensors"))
    for name, tensor in plain.items():
        if not name.endswith((".W_gate_up", ".W_down")):
            packed[name] = tensor
            continue
        stored, _ = fmt.quantize_chunked(tensor, CPU)
        packed.update({f"{name}.{suffix}": t.clone() for suffix, t in stored.tensors.items()})
        packed[f"{name}.comfy_quant"] = torch.tensor(list(json.dumps(stored.description).encode()), dtype=torch.uint8)
    save_file({k: v.contiguous() for k, v in packed.items()}, str(tmp_path / "qtip.safetensors"))
    assert open_weights(tmp_path / "qtip.safetensors", cfg, CPU).kind == "qtip"
    with torch.no_grad():
        a, b = (loaded(cfg, tmp_path / f"{kind}.safetensors")(*sample(cfg))[0] for kind in ("plain", "qtip"))
    assert 0 < float((a - b).norm() / a.norm()) < 0.5  # 2 bits are not exact; a wrong order of the values gives more than 1


def test_a_version_that_cannot_be_trained_is_refused(tmp_path) -> None:
    marker = torch.tensor(list(b'{"format": "ternary_x"}'), dtype=torch.uint8)
    save_file({"a.comfy_quant": marker, "a.weight": torch.zeros(1)}, str(tmp_path / "t.safetensors"))
    with pytest.raises(RuntimeError, match="'ternary_x'.* cannot be used for training"):
        open_weights(tmp_path / "t.safetensors", Magi2Config(**TINY), CPU)


def test_sound_length_follows_the_frames() -> None:
    cfg = Magi2Config()
    for seconds, fps in ((3.28, 12.5), (5.2, 12.5), (3.28, 25.0), (10.0, 25.0)):
        latents, rows = latent_lengths(cfg, seconds, fps)
        assert sound_rows(1 + 4 * (latents - 1), fps) == rows


# --- which version --------------------------------------------------------------------------------------------------

def test_the_version_is_taken_from_the_workspace_or_downloaded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(trainer_mod, "WORKSPACE", tmp_path)
    monkeypatch.setattr("latentflow.core.model_file_map.read_map", lambda: {})
    asked = []
    monkeypatch.setattr("latentflow.models.common.downloads.fetch_folder", lambda repo, patterns: asked.append(patterns) or tmp_path / "hub")
    assert Magi2Files({}).transformer_path() == tmp_path / "hub" / "w4a8_sharded"  # the default
    assert Magi2Files({"magi2_version": "qtip_2bit"}).transformer_path() == tmp_path / "hub" / "qtip_2bit_sharded"
    assert asked == [["w4a8_sharded/*"], ["qtip_2bit_sharded/*"]]
    home = tmp_path / "models" / "MAGI-2"
    (home / "qtip_2bit_sharded").mkdir(parents=True)
    (home / "qtip_2bit_sharded" / "a.safetensors").touch()
    (home / "entropack_1.7b_unified.safetensors").touch()
    assert Magi2Files({"magi2_version": "qtip_2bit"}).transformer_path() == home / "qtip_2bit_sharded"
    assert Magi2Files({"magi2_version": "entropack_1.7b"}).transformer_path() == home / "entropack_1.7b_unified.safetensors"
    assert len(asked) == 2
    with pytest.raises(ValueError, match="MAGI-2 Version"):
        Magi2Files({"magi2_version": "ternary"}).transformer_path()


def test_the_node_offers_every_version() -> None:
    from latentflow.core.registry import NodeRegistry

    param = next(p for p in NodeRegistry.get("dit_model").spec.params if p.name == "magi2_version")
    assert set(param.options) == set(VERSIONS) == set(weights_mod.SINGLE_FILES) and param.default == "w4a8"


def test_entropack_is_asked_for_only_when_it_is_read(monkeypatch) -> None:
    monkeypatch.setattr("latentflow.core.extra_packages.missing", lambda name: ["entropack"])

    def asks(**params) -> bool:
        node = GraphNode(id="d", type="dit_model", params={"architecture": "MAGI-2", "model_source": "huggingface_auto", **params})
        return any("entropack" in issue.message for issue in setup_issues([node]))

    assert asks(magi2_version="entropack_2.3b") and not asks(magi2_version="qtip_2bit") and not asks()


# --- the template ---------------------------------------------------------------------------------------------------

class FakeText:
    """12 numbers per word; counts the passes over the file."""

    passes: list[int] = []

    def __init__(self, *args) -> None:
        pass

    def encode(self, prompts, progress):
        self.passes.append(len(prompts))
        return [torch.randn(len(p.split()), 12) for p in prompts]

    def close(self) -> None:
        pass


def write_clip(path: Path, frames: int, sound: bool) -> None:
    import av

    rng = np.random.default_rng(1)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        voice = out.add_stream("aac", rate=44100) if sound else None
        for _ in range(frames):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8), format="rgb24")))
        out.mux(stream.encode(None))
        if voice is not None:
            samples = (np.sin(np.arange(44100 * frames // 25) / 20) * 0.3).astype(np.float32)
            block = av.AudioFrame.from_ndarray(np.stack([samples, samples]), format="fltp", layout="stereo")
            block.sample_rate, block.pts = 44100, 0
            for part in (block, None):
                out.mux(voice.encode(part))


@pytest.fixture()
def dataset(tmp_path) -> Path:
    folder = tmp_path / "clips"
    folder.mkdir()
    write_clip(folder / "a.mp4", 40, sound=True)
    write_clip(folder / "b.mp4", 40, sound=False)
    Image.fromarray(np.random.default_rng(2).integers(0, 255, (64, 96, 3), dtype=np.uint8)).save(folder / "c.png")
    for name in "abc":
        (folder / f"{name}.txt").write_text(f"a clip called {name}")
    return folder


def run_template(checkpoint: Path, dataset: Path, out: Path, golden, monkeypatch, **changes) -> tuple[list[str], list[dict]]:
    init_db()
    monkeypatch.setenv("LATENTFLOW_ALLOW_CPU_WITH_GPU", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("db_insert_metric", "db_update_run_progress"):
        monkeypatch.setattr(trainer_mod, name, lambda *a, **k: None)
    monkeypatch.setattr(trainer_mod, "gpu_state", lambda: {})
    monkeypatch.setattr("latentflow.training.node_history.insert_rows", lambda *a: None)
    monkeypatch.setattr(backend_mod, "load_video_encoder", lambda *a: video_encoder(golden))
    monkeypatch.setattr(backend_mod, "load_sound_encoder", lambda *a: sound_encoder(golden))
    monkeypatch.setattr(Magi2Files, "encoder_paths", lambda self: (Path("v"), Path("s"), Path("m")))
    monkeypatch.setattr("latentflow.models.magi2.text_encoder.Magi2TextEncoder", FakeText)
    monkeypatch.setattr("latentflow.models.magi2.text_encoder.text_encoder_path", lambda params: Path("t"))
    raw = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    settings = {
        "dataset_loader": {"source_uri": str(dataset), "modality": "mixed", "custom_width": 256, "custom_height": 256, "num_frames": 49},
        "latent_cache": {"cache_dir": str(out / "cache")},
        "dit_model": {"model_source": "local_safetensors_or_folder", "local_model_path": str(checkpoint), "magi2_config": TINY},
        "lora_adapter": {"rank": 4, "alpha": 4, "target_blocks": ""},
        "trainer_engine": {"max_steps": 6, "output_dir": str(out), "per_run_folder": False, "save_every_steps": 3, "resume_latest": False},
        "optimizer": {"learning_rate": 1e-3}}
    nodes = [GraphNode(id=n["id"], type=n["type"], params={**n["params"], **settings.get(n["type"], {}), **changes.get(n["type"], {})})
             for n in raw["nodes"]]
    edges = [GraphEdge(id=e["id"], source=e["source"], source_handle=e["sourceHandle"], target=e["target"], target_handle=e["targetHandle"])
             for e in raw["edges"]]
    logs, events = [], []

    async def go() -> None:
        async def emit(session, level, message):
            logs.append(message)

        async def broadcast(event):
            events.append(event)

        session = SimpleNamespace(run_id="r", tab_id="t", status="running", stop_event=asyncio.Event(), save_now_event=asyncio.Event(),
                                  metrics=[], logs=[], atlas_interval=0, model_atlas=None, atlas_trace=None)
        plan = GraphCompiler.compile(GraphPayload(name="t", modality="video", nodes=nodes, edges=edges))
        dit = next(n for n in plan.nodes_by_id.values() if n.type == "dit_model")
        await trainer_mod.TrainingRun(Magi2Backend, session, plan, dict(dit.params), plan.summary["steps"], plan.summary["learning_rate"],
                                      "mse(pred, target)", emit, broadcast).run()

    asyncio.run(go())
    return logs, [e for e in events if e.get("type") == "step_metrics" and not e.get("no_loss")]


def test_the_template_trains_on_clips_sound_and_pictures(tiny, dataset, golden, tmp_path, monkeypatch) -> None:  # noqa: F811
    seen, real = [], Magi2Backend.predict

    def watched(self, noisy, sigma, conditioning, references=None):
        seen.append((tuple(noisy.shape[2:]), tuple(conditioning.get("audio", torch.zeros(0, 0)).shape), conditioning["fps"]))
        return real(self, noisy, sigma, conditioning, references)

    monkeypatch.setattr(Magi2Backend, "predict", watched)
    FakeText.passes = []
    out = tmp_path / "run"
    _, steps = run_template(tiny, dataset, out, golden, monkeypatch)
    assert len(steps) == 6 and all(e["loss"] > 0 and e["grad_norm"] > 0 for e in steps)
    assert FakeText.passes == [3]  # every caption in one pass over the text encoder
    # with sound, without sound, and a picture
    # the clips last 1.6 seconds, 20 frames at 12.5 fps: 17 are used, not the 49 of the Dataset Loader
    assert {(shape[0], sound[0], fps) for shape, sound, fps in seen} == {(5, sound_rows(17, 12.5), 12.5), (5, 0, 12.5), (1, 0, 12.5)}
    state = load_file(str(out / "magi2_lora.safetensors"))
    assert any(t.any() for k, t in state.items() if k.endswith("lora_B")) and all(torch.isfinite(t).all() for t in state.values())
    # another version of the model keeps the encoded clips
    other = tmp_path / "other.safetensors"
    other.write_bytes(tiny.read_bytes())
    run_template(other, dataset, out, golden, monkeypatch)
    assert FakeText.passes == [3]


def test_the_sound_is_learned_too(tiny, golden) -> None:  # noqa: F811
    backend = Magi2Backend({"model_path": str(tiny), "magi2_config": TINY}, CPU)
    backend.load_transformer(True)
    from latentflow.models.common.adapters import AdapterSpec

    params = backend.add_lora(4, 4.0, "", AdapterSpec("LoRA"))
    text = {"embeds": torch.randn(4, 12), "fps": 12.5}
    noisy, level = torch.randn(1, 4, 3, 2, 4), torch.tensor([0.8])
    backend.predict(noisy, level, text)
    assert backend.extra_loss() is None
    backend.predict(noisy, level, {**text, "audio": torch.randn(32, 4)})
    loss = backend.extra_loss()
    loss.backward()
    assert loss > 0 and any(p.grad is not None and p.grad.any() for p in params) and backend.extra_loss() is None
