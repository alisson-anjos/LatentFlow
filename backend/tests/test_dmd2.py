"""DMD2 distillation, run for real on a MAGI-2 of a few thousand weights."""

from __future__ import annotations

import asyncio
import io
import json
import random
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save, save_file

import latentflow.nodes  # noqa: F401  (registers the node specs)
from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.models.magi2 import Magi2Config, Magi2Transformer
from latentflow.training import trainer as trainer_mod
from latentflow.training.dmd2 import dmd2_node
from latentflow.training.dmd2.inputs import read_embeddings, read_prompts, save_embedding
from latentflow.training.dmd2.objective import FAKE, GENERATOR, Dmd2Objective
from latentflow.training.dmd2.roles import AdapterRoles
from latentflow.training.dmd2.run import Dmd2Run
from latentflow.training.dmd2.settings import Clip, Dmd2Settings, Stream, parse_clips
from latentflow.training.backends.magi2 import Magi2Backend

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "59_magi2_dmd2_distill.json"
TINY = dict(hidden_size=32, num_layers=4, num_streams=2, num_heads_q=4, num_heads_kv=2, head_dim=16, dense_first_layers=1,
            dense_last_layers=1, dense_intermediate_size=32, num_moe_heads=2, num_experts=4, top_k=2, routed_size=32,
            expert_intermediate_size=16, shared_intermediate_size=16, modality_intermediate_size=16, video_channels=4,
            audio_channels=4, text_dim=12, time_channels=8)


@pytest.fixture()
def tiny(tmp_path: Path) -> Path:
    """A checkpoint of the tiny model, in the layout of the real one."""
    torch.manual_seed(1)
    model = Magi2Transformer(Magi2Config(**TINY))
    tensors = {}
    for name, shape in model.weight_names().items():
        small = "norm" not in name and not name.endswith(("sinks", "bias"))
        tensors[name] = torch.randn(shape) * 0.6 / shape[-1] ** 0.5 if small else (torch.ones(shape) if "norm" in name else torch.zeros(shape))
    save_file(tensors, str(tmp_path / "tiny.safetensors"))
    return tmp_path / "tiny.safetensors"


@pytest.fixture()
def embeddings(tmp_path: Path) -> Path:
    folder = tmp_path / "embeddings"
    folder.mkdir()
    for i in range(3):
        save_file({"text": torch.randn(4 + i, 12)}, str(folder / f"p{i}.safetensors"), metadata={"prompt": f"prompt {i}"})
    return folder


def backend(tiny: Path) -> Magi2Backend:
    made = Magi2Backend({"model_path": str(tiny), "magi2_config": TINY}, torch.device("cpu"))
    made.load_transformer(True)
    return made


def graph(tiny: Path, embeddings: Path, out: Path, **changes: dict) -> GraphPayload:
    """The workflow of the template, on the tiny model."""
    raw = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    settings = {
        "text_embeddings": {"path": str(embeddings)}, "noise_clips": {"clips": "64x48 0.7s 12.5fps 2\n32x32 0.4s 25fps"},
        "dit_model": {"model_source": "local_safetensors_or_folder", "local_model_path": str(tiny), "magi2_config": TINY},
        "lora_adapter": {"rank": 4, "alpha": 4, "target_blocks": ""},
        "dmd2_distillation": {"generation_steps": "2, 3", "rounds_per_step": 1, "warmup_rounds": 1, "even_noise_share": 0.4},
        "trainer_engine": {"max_steps": 3, "output_dir": str(out), "per_run_folder": False, "save_every_steps": 2, "resume_latest": False},
        "optimizer": {"learning_rate": 1e-3}}
    nodes = []
    for node in raw["nodes"]:
        params = {**node["params"], **settings.get(node["type"], {}), **changes.get(node["type"], {})}
        nodes.append(GraphNode(id=node["id"], type=node["type"], params=params))
    edges = [GraphEdge(id=e["id"], source=e["source"], source_handle=e["sourceHandle"], target=e["target"], target_handle=e["targetHandle"])
             for e in raw["edges"]]
    return GraphPayload(name="t", modality="video", nodes=nodes, edges=edges)


def train(payload: GraphPayload, monkeypatch) -> tuple[list[str], list[dict]]:
    monkeypatch.setenv("LATENTFLOW_ALLOW_CPU_WITH_GPU", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(trainer_mod, "db_insert_metric", lambda *a, **k: None)
    monkeypatch.setattr(trainer_mod, "db_update_run_progress", lambda *a, **k: None)
    monkeypatch.setattr(trainer_mod, "gpu_state", lambda: {})
    monkeypatch.setattr("latentflow.training.node_history.insert_rows", lambda *a: None)
    logs, events = [], []

    async def go() -> None:
        async def emit(session, level, message):
            logs.append(message)

        async def broadcast(event):
            events.append(event)

        session = SimpleNamespace(run_id="r", tab_id="t", status="running", stop_event=asyncio.Event(), save_now_event=asyncio.Event(),
                                  metrics=[], logs=[], atlas_interval=0, model_atlas=None, atlas_trace=None)
        plan = GraphCompiler.compile(payload)
        dit = next(n for n in plan.nodes_by_id.values() if n.type == "dit_model")
        await Dmd2Run(Magi2Backend, session, plan, dict(dit.params), plan.summary["steps"], plan.summary["learning_rate"], "mse(pred, target)",
                      emit, broadcast).run()

    asyncio.run(go())
    return logs, [e for e in events if e.get("type") == "step_metrics"]


# --- the workflow ---------------------------------------------------------------------------------------------------

def test_the_template_trains_and_writes_a_lora_that_the_node_reads(tiny, embeddings, tmp_path, monkeypatch) -> None:
    out = tmp_path / "run"
    logs, steps = train(graph(tiny, embeddings, out), monkeypatch)
    assert [e["step"] for e in steps] == [1, 2, 3]
    assert all(e["loss"] > 0 and e["grad_norm"] > 0 for e in steps)
    assert any("warm-up 1/1" in line for line in logs)
    files = sorted(f.name for f in out.glob("*.safetensors"))
    assert files == ["magi2_dmd2.safetensors", "magi2_dmd2_step000002.safetensors"]
    final = next(f for f in out.glob("*.safetensors") if "_step" not in f.name)
    state = load_file(str(final))
    assert state["block.layers.1.attention.linear_qkv.lora_A"].shape == (4, 32)
    assert state["block.layers.0.attention.linear_qkv.lora_B"].shape == (3, 64 + 2 * 32, 4)  # one per modality
    assert all(torch.isfinite(t).all() for t in state.values()) and any(t.any() for k, t in state.items() if k.endswith("lora_B"))
    with safe_open(str(final), "pt") as handle:
        assert handle.metadata()["lora_rank"] == "4" and handle.metadata()["ss_steps"] == "3"
    assert json.loads((out / "run_summary.json").read_text())["method"] == "DMD2"


def test_resuming_gives_the_same_weights_as_never_stopping(tiny, embeddings, tmp_path, monkeypatch) -> None:
    whole, half, rest = (tmp_path / name for name in ("whole", "half", "rest"))
    train(graph(tiny, embeddings, whole, trainer_engine={"max_steps": 10, "save_every_steps": 0}), monkeypatch)
    train(graph(tiny, embeddings, half, trainer_engine={"max_steps": 10, "save_every_steps": 0}), monkeypatch)  # deterministic at all
    name = next(f.name for f in whole.glob("*.safetensors"))
    assert all(torch.equal(a, b) for a, b in zip(load_file(str(whole / name)).values(), load_file(str(half / name)).values()))
    part = graph(tiny, embeddings, tmp_path / "part", trainer_engine={"max_steps": 10, "save_every_steps": 0})
    monkeypatch.setattr("latentflow.training.dmd2.run.compute_scheduled_lr", lambda lr, *a: lr)
    next(n for n in part.nodes if n.type == "trainer_engine").params["max_steps"] = 4
    train(part, monkeypatch)
    logs, steps = train(graph(tiny, embeddings, rest, trainer_engine={
        "max_steps": 10, "save_every_steps": 0, "resume_from_checkpoint": str(tmp_path / "part" / name)}), monkeypatch)
    assert [e["step"] for e in steps] == list(range(5, 11))
    assert any("whole training continues" in line for line in logs) and not any("warm-up" in line for line in logs)
    a, b = load_file(str(whole / name)), load_file(str(rest / name))
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_continuing_from_a_lora_and_training_only_a_part_of_it(tiny, embeddings, tmp_path, monkeypatch) -> None:
    train(graph(tiny, embeddings, tmp_path / "first"), monkeypatch)
    first = next(f for f in (tmp_path / "first").glob("*.safetensors") if "_step" not in f.name)
    logs, _ = train(graph(tiny, embeddings, tmp_path / "second", lora_adapter={"init_from_lora_path": str(first)},
                          dmd2_distillation={"learn_blocks": "1-2", "learn_modules": "attention", "warmup_rounds": 0, "keep_start": 0.01}), monkeypatch)
    assert any("warm-up 20/20" in line for line in logs)
    second = next(f for f in (tmp_path / "second").glob("*.safetensors") if "_step" not in f.name)
    old, new = load_file(str(first)), load_file(str(second))
    assert set(old) == set(new)
    for key in old:
        learns = key.startswith(("block.layers.1.attention", "block.layers.2.attention"))
        assert torch.equal(old[key], new[key]) != learns, key


def test_a_dataset_in_the_workflow_is_refused(tiny, embeddings, tmp_path, monkeypatch) -> None:
    payload = graph(tiny, embeddings, tmp_path / "run")
    payload.nodes.append(GraphNode(id="noise", type="noise_scheduler", params={}))
    trainer = next(n.id for n in payload.nodes if n.type == "trainer_engine")
    payload.edges.append(GraphEdge(id="x", source="noise", source_handle="schedule", target=trainer, target_handle="noise_schedule"))
    with pytest.raises(RuntimeError, match="no effect in it: noise_scheduler"):
        train(payload, monkeypatch)


# --- the method -----------------------------------------------------------------------------------------------------

class Points:
    """The simplest model there is: clean data is one point, and the exact velocity towards it is known."""

    def __init__(self) -> None:
        self.transformer = torch.nn.Module()
        self.transformer.layer = torch.nn.Linear(3, 2, bias=False)
        self.goal = torch.tensor([1.5, -1.0])
        from latentflow.models.common.lora import inject_lora
        inject_lora(self.transformer, ["layer"], 2, 2.0)

    def few_step_streams(self):
        return (Stream("video", 1.0),)

    def few_step_noise(self, clip):
        return [torch.randn(256, 2)]

    def few_step_predict(self, noisy, times, conditioning, clip):
        t = max(times[0], 0.02)
        # the teacher is wrong by the frozen layer, which every adapter can correct or make worse
        change = self.transformer.layer(torch.ones(1, 3)) - self.transformer.layer.base(torch.ones(1, 3))
        return [(noisy[0] - self.goal - change) / t]


def test_the_generator_moves_to_the_teacher() -> None:
    torch.manual_seed(0)
    points = Points()
    roles = AdapterRoles(points.transformer, GENERATOR)
    roles.copy(GENERATOR, FAKE)
    with torch.no_grad():  # a generator that makes the wrong point
        roles.sets[GENERATOR]["layer.lora_up"].normal_(std=4.0)
    settings = Dmd2Settings(steps=(2, 3), fake_updates=4)
    make = lambda name, lr: torch.optim.AdamW(roles.parameters(name), lr=lr, betas=(0.0, 0.999), weight_decay=0.0)
    objective = Dmd2Objective(points, roles, settings, make(GENERATOR, 0.01), make(FAKE, 0.05), random.Random(0))

    def error() -> float:
        roles.use(GENERATOR)
        with torch.no_grad():
            layer = points.transformer.layer
            return float((layer(torch.ones(1, 3)) - layer.base(torch.ones(1, 3))).norm())

    before = error()
    warm = [objective.round({}, Clip(16, 16, 1, 1), False).fake_loss["video"] for _ in range(20)]
    assert warm[-1] < warm[0] and error() == before  # the warm-up leaves the generator alone
    for _ in range(300):
        objective.round({}, Clip(16, 16, 1, 1), True)
    assert before > 0.5 and error() < 0.2 * before


def test_adapter_sets_do_not_mix() -> None:
    points = Points()
    roles = AdapterRoles(points.transformer, GENERATOR)
    roles.copy(GENERATOR, FAKE)
    with torch.no_grad():
        roles.sets[FAKE]["layer.lora_up"].fill_(1.0)
    x, layer = torch.ones(1, 3), points.transformer.layer
    plain = layer.base(x)
    assert torch.equal(layer(x), plain)
    with roles.using(FAKE):
        assert not torch.equal(layer(x), plain)
        with roles.using(None):
            assert torch.equal(layer(x), plain)
    assert roles.active == GENERATOR and torch.equal(layer(x), plain)
    assert set(roles.state(FAKE)) == {"layer.lora_down", "layer.lora_up"}


# --- inputs ---------------------------------------------------------------------------------------------------------

def test_clips_and_settings() -> None:
    assert parse_clips("448x256 3.3s 12.5fps 2\n\n640 x 352 5s 25fps") == (Clip(448, 256, 3.3, 12.5, 2.0), Clip(640, 352, 5.0, 25.0, 1.0))
    for wrong in ("", "448x256", "0x256 1s 25fps"):
        with pytest.raises(ValueError, match="Noise Clips"):
            parse_clips(wrong)
    with pytest.raises(ValueError, match="Generation Steps"):
        Dmd2Settings.of({"generation_steps": "six"})
    with pytest.raises(ValueError, match="Lowest Noise"):
        Dmd2Settings.of({"noise_min": 0.9})


# --- F1 / gc558 3-stage pipeline tests ------------------------------------------------------------------------------

@pytest.fixture()
def teacher_pairs(tmp_path: Path) -> Path:
    folder = tmp_path / "teacher_pairs"
    folder.mkdir()
    for i in range(3):
        x0_v = torch.randn(4, 3, 3, 4)
        x1_v = torch.randn(4, 3, 3, 4)
        x0_a = torch.randn(8, 4)
        x1_a = torch.randn(8, 4)
        knots_t = torch.tensor([1.0, 0.9545, 0.875, 0.70, 0.0], dtype=torch.float32)
        knots_v = torch.stack([(1.0 - t) * x0_v + t * x1_v for t in knots_t])
        knots_a = torch.stack([(1.0 - t) * x0_a + t * x1_a for t in knots_t])
        save_file(
            {
                "x0_video": x0_v,
                "x1_video": x1_v,
                "x0_audio": x0_a,
                "x1_audio": x1_a,
                "text": torch.randn(5, 12),
                "knots_video": knots_v,
                "knots_audio": knots_a,
                "knots_t": knots_t,
            },
            str(folder / f"pair_{i:04d}.safetensors"),
            metadata={"prompt": f"teacher prompt {i}", "fps": "12.5"},
        )
    return folder


def test_f1_full_3stage_pipeline_warmstart_phased_dmd2_gan_grpo(tiny, embeddings, teacher_pairs, tmp_path, monkeypatch) -> None:
    """Validates all gc558 ingredients end-to-end: Stage 1 ODE Warm-Start (knots + I2V) -> Stage 2 Phased-DMD2
    (student_high/low, AudioAnchor, Video-Only Critic GAN) -> Stage 3 Flow-GRPO RL polish -> 2-bank export & reload."""
    from latentflow.models.magi2 import lora_file as magi2_lora_file
    from latentflow.training.dmd2.objective import GENERATOR_HIGH, GENERATOR_LOW

    out = tmp_path / "f1_run"
    payload = graph(
        tiny,
        embeddings,
        out,
        dmd2_distillation={
            "generation_steps": "4",
            "rounds_per_step": 1,
            "fake_updates": 1,
            "warmup_rounds": 1,
            "phased": True,
            "phase_split_t": 0.88,
            "audio_anchor_weight": 1.0,
            "video_gan_weight": 0.05,
            "real_latents_path": str(teacher_pairs),
            "warmstart_steps": 2,
            "warmstart_lr": 1e-3,
            "i2v_ratio": 0.5,
            "grpo_steps": 2,
            "grpo_group_size": 2,
            "grpo_kl_weight": 0.02,
            "grpo_lr": 1e-4,
        },
        trainer_engine={"max_steps": 3, "save_every_steps": 0},
    )
    logs, steps = train(payload, monkeypatch)

    assert any("[Stage 1 · Warm-Start]" in line and "knots=True" in line for line in logs)
    assert any("Video-Only Critic GAN enabled" in line for line in logs)
    assert any("[Stage 3 · Flow-GRPO]" in line for line in logs)
    assert [e["step"] for e in steps] == [1, 2, 3]

    # Unified 2-bank LoRA + standalone *_high / *_low exports must all exist and be finite
    final = out / "magi2_dmd2.safetensors"
    high_file = out / "magi2_dmd2_high.safetensors"
    low_file = out / "magi2_dmd2_low.safetensors"
    assert final.is_file() and high_file.is_file() and low_file.is_file()

    state = load_file(str(final))
    assert any(k.endswith(".student_high") for k in state)
    assert any(k.endswith(".student_low") for k in state)
    assert all(torch.isfinite(t).all() for t in state.values())
    with safe_open(str(final), "pt") as handle:
        meta = handle.metadata()
        assert meta["phase_split_t"] == "0.88"
        assert meta["lora_banks"] == "student_high,student_low"

    # Verify load_phased reloads both banks cleanly into a fresh model
    b = backend(tiny)
    from latentflow.models.common.adapters import AdapterSpec
    b.add_lora(4, 4.0, "attention.linear_qkv, attention.linear_proj", AdapterSpec())
    roles = AdapterRoles(b.transformer, GENERATOR_HIGH)
    roles.copy(GENERATOR_HIGH, GENERATOR_LOW)
    loaded, _ = magi2_lora_file.load_phased(b.transformer, roles, {GENERATOR_HIGH: GENERATOR_HIGH, GENERATOR_LOW: GENERATOR_LOW}, final)
    assert loaded > 0
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["method"] == "Phased-DMD2" and summary["warmstart_steps"] == 2 and summary["grpo_steps"] == 2


def test_finishing_real_clips_trains_only_the_late_bank(tiny, embeddings, teacher_pairs, tmp_path, monkeypatch) -> None:
    out = tmp_path / "real_start"
    rows = backend(tiny).few_step_noise(Clip(64, 48, 9 / 12.5, 12.5))[1].shape[0]
    for file in teacher_pairs.glob("*.safetensors"):  # the sound of a real clip is as long as its picture
        tensors = {k: v for k, v in load_file(str(file)).items() if k in ("x0_video", "text")}
        save_file({**tensors, "x0_audio": torch.randn(rows, 4)}, str(file), metadata={"fps": "12.5"})
    payload = graph(
        tiny, embeddings, out,
        dmd2_distillation={"generation_steps": "4, 6", "step_noise_levels": "4: shift 5, 6: logsnr", "fake_updates": 1, "phased": True, "phase_split_t": 0.88, "video_gan_weight": 0.05,
                           "real_latents_path": str(teacher_pairs), "real_start_ratio": 1.0},
        trainer_engine={"max_steps": 3, "save_every_steps": 0},
    )
    _, steps = train(payload, monkeypatch)
    assert [e["step"] for e in steps] == [1, 2, 3]
    state = load_file(str(out / "magi2_dmd2.safetensors"))
    assert all(torch.isfinite(t).all() for t in state.values())
    ups = [k for k in state if ".lora_B." in k]
    assert all(state[k].abs().max() == 0 for k in ups if k.endswith("student_high"))
    assert any(state[k].abs().max() > 0 for k in ups if k.endswith("student_low"))


@pytest.mark.parametrize("learns, stays", [("high", "low"), ("low", "high")])
def test_only_one_phase_learns_and_the_other_stays(tiny, embeddings, tmp_path, monkeypatch, learns, stays) -> None:
    out = tmp_path / learns
    change = {"generation_steps": "4, 6", "step_noise_levels": "6: logsnr", "fake_updates": 1, "phased": True, "phase_split_t": 0.88, "learn_phase": learns}
    _, steps = train(graph(tiny, embeddings, out, dmd2_distillation=change, trainer_engine={"max_steps": 4, "save_every_steps": 0}), monkeypatch)
    assert [e["step"] for e in steps] == [1, 2, 3, 4]
    state = load_file(str(out / "magi2_dmd2.safetensors"))
    ups = [k for k in state if ".lora_B." in k]
    assert all(state[k].abs().max() == 0 for k in ups if k.endswith(f"student_{stays}"))
    assert any(state[k].abs().max() > 0 for k in ups if k.endswith(f"student_{learns}"))


def test_learn_phase_and_resume_warmup_settings() -> None:
    assert Dmd2Settings.of({}).warmup_rounds(True, True) == 0
    assert Dmd2Settings.of({"resume_warmup_rounds": 8}).warmup_rounds(True, True) == 8
    with pytest.raises(ValueError, match="Phase That Learns"):
        Dmd2Settings.of({"learn_phase": "middle"})


def test_perexpert_versions_and_vram_cache_param() -> None:
    from latentflow.models.magi2.weights import VERSIONS

    for v in ("entropack_perexpert_3.4b", "entropack_perexpert_3b", "entropack_perexpert_2.2b", "entropack_perexpert_1.8b"):
        assert v in VERSIONS
    assert VERSIONS["entropack_perexpert_2.2b"] == 147
    assert Dmd2Settings.of({"keep_start": 0, "sound_weight": 0}).sound_weight == 0


def test_prompts_from_every_source(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("one\n\ntwo\nlines\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text('{"caption": "x"}\n"y"\n', encoding="utf-8")
    texts = lambda params: [p.text for p in read_prompts(params, Path)]
    assert texts({"prompts": "a\n\n b "}) == ["a", "b"]
    assert texts({"source": "file_or_folder", "path": str(tmp_path / "a.txt"), "layout": "blank_line_between"}) == ["one", "two\nlines"]
    assert texts({"source": "file_or_folder", "path": str(tmp_path / "b.jsonl")}) == ["x", "y"]
    assert texts({"source": "file_or_folder", "path": str(tmp_path)}) == ["one\n\ntwo\nlines"]
    with pytest.raises(ValueError, match="no prompts"):
        read_prompts({"prompts": " "}, Path)


def test_embeddings_from_a_folder_and_from_a_tar(tmp_path) -> None:
    prompts = read_prompts({"prompts": "a\nb"}, Path)
    for i, prompt in enumerate(prompts):
        prompt.conditioning = {"embeds": torch.full((2 + i, 5), float(i))}
        save_embedding(tmp_path / "saved", i, prompt)
    again = read_embeddings({"path": str(tmp_path / "saved")}, Path)
    assert [p.text for p in again] == ["a", "b"] and again[1].conditioning["embeds"].shape == (3, 5)
    with tarfile.open(tmp_path / "all.tar", "w") as archive:
        data = save({"text": torch.zeros(1, 7, 5)})
        info = tarfile.TarInfo("pairs/x.safetensors")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    assert read_embeddings({"path": str(tmp_path / "all.tar")}, Path)[0].conditioning["embeds"].shape == (7, 5)


def test_a_node_that_is_not_connected_does_not_start_a_distillation(tiny, embeddings, tmp_path) -> None:
    payload = graph(tiny, embeddings, tmp_path)
    assert dmd2_node(GraphCompiler.compile(payload)) is not None
    plan = SimpleNamespace(nodes_by_id={n.id: n for n in payload.nodes}, edges=[])
    assert dmd2_node(plan) is None


def test_list_fields_write_text_that_the_training_reads() -> None:
    """The interface writes these texts from its fields (frontend/src/components/ListFields.tsx)."""
    from latentflow.models.common.lora import parse_block_filter
    from latentflow.nodes.distillation import Dmd2DistillationNode, NoiseClipsNode
    from latentflow.training.dmd2.settings import parse_clips, parse_levels, parse_steps

    editors = {p.name: p.editor for node in (NoiseClipsNode, Dmd2DistillationNode) for p in node.spec.params if p.editor}
    assert editors == {"clips": "clips", "generation_steps": "numbers", "step_noise_levels": "levels", "learn_blocks": "ranges", "learn_modules": "words",
                       "grpo_reward_weights": "weights"}
    clips = parse_clips("256x448 5s 25fps 0.5\n1280x720 1.4s 12.5fps 3")
    assert [(c.width, c.height, c.seconds, c.fps, c.weight) for c in clips] == [(256, 448, 5, 25, 0.5), (1280, 720, 1.4, 12.5, 3)]
    assert parse_steps("4, 6, 8") == (4, 6, 8)
    assert parse_levels("4: shift 5.5, 6: logsnr") == {4: "shift 5.5", 6: "logsnr"}
    assert parse_block_filter("3,10-25") == [(None, 3, 3), (None, 10, 25)]
