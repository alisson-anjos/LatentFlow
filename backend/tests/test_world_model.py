"""World model (agent JEPA) in the Model Architect: dataset, model, losses, trainer, probe, export, nodes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from latentflow.architect.blueprint import ArchitectureBlueprint, BlockStackSpec, InputStemSpec, OutputHeadSpec, inspect_blueprint
from latentflow.architect.world_model import WorldModelArchitecture, effective_rank, parse_sensors, sigreg
from latentflow.engine.episodes import load_episodes


def _episodes(folder: Path, files: int = 4, T: int = 40, B: int = 3) -> None:
    """A toy agent: position p moves by its action; it sees a noisy 20-value 'retina' of p and a 2-value sense."""
    folder.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    for f in range(files):
        p = torch.zeros(T, B, 2)
        a = torch.rand(T, B, 2, generator=g) * 2 - 1
        for t in range(1, T):
            p[t] = (p[t - 1] + 0.1 * a[t - 1]).clamp(-1, 1)
        basis = torch.linspace(-1, 1, 10)
        retina = torch.cat([torch.exp(-((p[..., :1] - basis) ** 2) * 8), torch.exp(-((p[..., 1:] - basis) ** 2) * 8)], -1)
        tensors = {"retina": retina.half(), "sense": (p * 0.5).half(), "action": a.half(), "teacher": (-p).half(),
                   "probe": p.half(), "event": (p.norm(dim=-1, keepdim=True) > 0.9).half(), "layout": torch.zeros(5)}
        save_file(tensors, str(folder / f"ep{f:03d}.safetensors"))
        (folder / f"ep{f:03d}.json").write_text(json.dumps({"dt": 0.1}))


def _blueprint(**stem) -> ArchitectureBlueprint:
    s = dict(stem_type="sensor_embed", sensors="retina:20, sense:2", sensor_patch=8, hidden_size=64, latent_dim=32,
             action_dim=2, context_len=8)
    s.update(stem)
    return ArchitectureBlueprint(
        name="toy_wm", modality="world_model", stem=InputStemSpec(**s),
        stacks=[BlockStackSpec(name="encoder", num_layers=1, hidden_size=64, num_heads=4, num_kv_heads=4, modulation="none"),
                BlockStackSpec(name="predictor", num_layers=2, hidden_size=64, num_heads=4, num_kv_heads=4, modulation="none")],
        head=OutputHeadSpec(head_type="latent_predictor", objective="jepa_sigreg", pred_horizon=3, extra_heads="probe:2"))


def test_parse_sensors_and_errors():
    assert [(s.name, s.dim) for s in parse_sensors("lum:4107, senses:6")] == [("lum", 4107), ("senses", 6)]
    with pytest.raises(ValueError):
        parse_sensors("lum")
    with pytest.raises(ValueError):
        parse_sensors("")


def test_sigreg_tells_gaussian_from_collapse():
    torch.manual_seed(0)
    g = torch.randn(4096, 32)
    assert sigreg(g) < 0.01
    assert sigreg(torch.zeros(4096, 32) + 1e-3 * torch.randn(4096, 32)) > 0.2
    assert sigreg(4 * g) > 0.2
    assert effective_rank(g) > 25 and effective_rank(g[:, :1].repeat(1, 32)) < 2


def test_episode_dataset_split_and_shapes(tmp_path):
    _episodes(tmp_path / "eps")
    ds = load_episodes(tmp_path / "eps", observations="retina, sense", action="action", imitate="teacher",
                       targets="probe", probes="probe, event", val_fraction=0.25)
    assert ds.dims == {"retina": 20, "sense": 2, "action": 2, "teacher": 2, "probe": 2, "event": 1}
    assert len(ds.files["val"]) == 1 and len(ds.files["train"]) == 3
    assert not set(ds.files["val"]) & set(ds.files["train"])
    assert len(ds.seqs["train"]) == 9 and ds.dt == pytest.approx(0.1)
    b = ds.sample(5, 8, "train")
    assert b["retina"].shape == (5, 8, 20) and b["retina"].dtype == torch.float32
    assert ds.sensor_spec() == "retina:20, sense:2"
    with pytest.raises(KeyError):
        load_episodes(tmp_path / "eps", observations="nope")


@pytest.mark.parametrize("memory", [False, True])
def test_model_losses_and_gradients(memory):
    torch.manual_seed(0)
    m = WorldModelArchitecture(_blueprint(plastic_memory=memory, memory_units=128))
    B, T = 4, 8
    batch = {"retina": torch.rand(B, T, 20), "sense": torch.rand(B, T, 2), "action": torch.rand(B, T, 2),
             "imitate": torch.rand(B, T, 2), "probe": torch.rand(B, T, 2)}
    out = m.losses(batch, {"prediction": 1, "sigreg": 0.1, "policy": 1, "heads": 1})
    assert {"prediction", "sigreg", "policy", "head:probe", "total"} <= set(out)
    assert all(math.isfinite(float(v)) for v in out.values())
    out["total"].backward()
    assert m.tokenizer.proj["retina"].weight.grad.abs().sum() > 0
    assert m.policy[0].weight.grad.abs().sum() > 0
    if memory:
        assert m.memory.modulator[0].weight.grad.abs().sum() > 0          # the learned dopamine gets a gradient
        assert m.memory.log_eta.grad is not None
    info = inspect_blueprint(m.blueprint)
    assert info["total_params"] == m.exact_param_counts()["total_params"]


def test_prediction_is_causal():
    """Changing a future step must not change the belief or the predictions of earlier steps."""
    torch.manual_seed(0)
    m = WorldModelArchitecture(_blueprint()).eval()
    B, T = 2, 8
    obs = {"retina": torch.rand(B, T, 20), "sense": torch.rand(B, T, 2)}
    act = torch.rand(B, T, 2)
    with torch.no_grad():
        h1, _ = m.belief(m.encode(obs), act)
        obs2 = {k: v.clone() for k, v in obs.items()}
        obs2["retina"][:, 5:] += 1.0
        h2, _ = m.belief(m.encode(obs2), act)
    assert torch.allclose(h1[:, :5], h2[:, :5], atol=1e-5)
    assert not torch.allclose(h1[:, 5:], h2[:, 5:])


def test_train_probe_export_roundtrip(tmp_path):
    from latentflow.architect.world_model_probe import probe_report, render_report
    from latentflow.architect.world_model_trainer import train_world_model

    _episodes(tmp_path / "eps", files=4, T=60, B=4)
    ds = load_episodes(tmp_path / "eps", observations="retina, sense", action="action", imitate="teacher",
                       targets="probe", probes="probe, event", val_fraction=0.25)
    torch.manual_seed(0)
    m = WorldModelArchitecture(_blueprint())
    seen = []
    summary = train_world_model(m, ds, tmp_path / "out", steps=60, batch_size=16, lr=2e-3, sample_every=30,
                                device_str="cpu", precision="fp32", on_metrics=seen.append)
    assert summary["steps_completed"] == 60 and len(seen) == 60
    assert summary["final_loss"] < summary["initial_loss"]
    assert {"prediction", "sigreg", "policy", "head:probe"} <= set(seen[-1]["loss_breakdown"])
    assert all(Path(s).is_file() for s in summary["samples"])
    report = probe_report(m, ds, ["probe"], event_key="event", ahead_steps=2, windows=64, device="cpu")
    r2 = report["probes"]["probe"]["from_belief_now"]
    assert len(r2) == 2 and max(r2) > 0.3                                  # it knows where it is from its senses
    assert "from_belief_ahead" in report["probes"]["probe"]
    render_report(report, {}, tmp_path / "probe.png", "toy")
    assert (tmp_path / "probe.png").is_file()

    # the exported folder loads back into an identical model
    out = tmp_path / "out"
    assert (out / "model.safetensors").is_file() and (out / "config.json").is_file()
    code = (out / "model.py").read_text()
    assert "WorldModelArchitecture" in code
    cfg = json.loads((out / "config.json").read_text())
    m2 = WorldModelArchitecture(ArchitectureBlueprint.model_validate(cfg["blueprint"]))
    info = m2.warm_start_from_safetensors(out / "model.safetensors")
    assert info["skipped"] == 0 and info["copied"] == len(m2.state_dict())


def test_incompatible_dataset_is_explained(tmp_path):
    from latentflow.architect.world_model_trainer import check_compatible

    _episodes(tmp_path / "eps")
    ds = load_episodes(tmp_path / "eps", observations="retina", action="action")
    with pytest.raises(ValueError, match="sense"):
        check_compatible(WorldModelArchitecture(_blueprint()), ds)


def test_old_modalities_unchanged():
    """The default blueprint and an image DiT still inspect exactly as before (no world-model fields leak)."""
    bp = ArchitectureBlueprint()
    info = inspect_blueprint(bp)
    assert info["modality"] == "image_dit" and info["total_params"] > 0
    assert bp.stem.stem_type == "patch_embed_2d" and bp.head.objective == "flow_matching"


def test_nodes_registered():
    import latentflow.nodes  # noqa: F401
    from latentflow.core.registry import NodeRegistry

    for t in ("episode_dataset", "world_model_probe", "environment", "environment_rollout", "train_policy_in_environment"):
        assert NodeRegistry.get(t) is not None
    stem = NodeRegistry.get("arch_input_stem").get_spec()
    assert "world_model" in next(p for p in stem.params if p.name == "modality").options


_TOY_ENV = """
import torch

class ToyEnv:
    action_dim = 2
    dt = 0.1

    def __init__(self, batch, seed, device="cpu", goal_radius=0.2):
        self.B, self.seed, self.dev, self.r = batch, seed, device, goal_radius

    def reset(self):
        g = torch.Generator().manual_seed(self.seed)
        self.p = (torch.rand(self.B, 2, generator=g) * 2 - 1).to(self.dev)
        self.hits = torch.zeros(self.B, device=self.dev)
        self.n = 0

    def observe(self):
        basis = torch.linspace(-1, 1, 10, device=self.dev)
        retina = torch.cat([torch.exp(-((self.p[:, :1] - basis) ** 2) * 8), torch.exp(-((self.p[:, 1:] - basis) ** 2) * 8)], -1)
        return {"retina": retina, "sense": self.p * 0.5}

    def expert(self):
        return (-self.p * 5).clamp(-1, 1)

    def step(self, action):
        self.p = (self.p + 0.1 * action).clamp(-1, 1)
        hit = (self.p.norm(dim=1) < self.r).float()
        self.hits += hit
        self.n += 1
        done = hit.bool()
        self.p = torch.where(done[:, None], torch.rand_like(self.p) * 2 - 1, self.p)
        return {"reward": hit, "done": done, "probe": self.p.clone()}

    def summary(self):
        return {"hits_per_step": float(self.hits.mean()) / max(1, self.n)}
"""


def _toy_factory(tmp_path, batch=8):
    from latentflow.engine.environments import EnvironmentFactory

    f = tmp_path / "toy_env.py"
    f.write_text(_TOY_ENV)
    return EnvironmentFactory(f"{f}:ToyEnv", {}, batch=batch, seed=3, device="cpu")


def test_environment_plugin_rollout_and_dagger_recording(tmp_path):
    from latentflow.engine.environments import rollout

    fac = _toy_factory(tmp_path)
    info = fac.describe()
    assert info["action_dim"] == 2 and info["has_expert"] and info["observations"] == {"retina": 20, "sense": 2}
    model = WorldModelArchitecture(_blueprint()).eval()
    expert = rollout(fac, None, steps=30, driver="expert")
    assert expert["reward_per_step"] > 0 and "environment" in expert and expert["reward_per_minute"] is not None
    rec = tmp_path / "dagger"
    mix = rollout(fac, model, steps=12, driver="mix", model_share=0.5, record_dir=rec, episode_name="ep000")
    assert "ms_per_decision" in mix
    ds = load_episodes(rec, observations="retina, sense", action="action", imitate="expert", probes="probe", val_fraction=0.0)
    assert ds.dims == {"retina": 20, "sense": 2, "action": 2, "expert": 2, "probe": 2}
    assert len(ds.seqs["train"]) == 8 and ds.seqs["train"][0]["retina"].shape == (12, 20)
    both = load_episodes(f"{rec}, {rec}", observations="retina, sense", val_fraction=0.0)
    assert len(both.seqs["train"]) == 16
    with pytest.raises(RuntimeError, match="needs a world model"):
        rollout(fac, None, steps=2, driver="model")


def test_ppo_trains_policy_on_frozen_world_model(tmp_path):
    from latentflow.architect.world_model_rl import train_policy_in_environment

    fac = _toy_factory(tmp_path, batch=16)
    model = WorldModelArchitecture(_blueprint())
    enc_before = next(model.encoder.parameters()).detach().clone()
    out = train_policy_in_environment(model, fac, tmp_path / "rl", iterations=3, rollout_steps=16, minibatch=64,
                                      ppo_epochs=2, imitation_weight=0.5, eval_every=2, eval_steps=20)
    assert out["iterations"] == 3 and Path(out["weights_path"]).exists()
    assert (Path(out["weights_path"]).parent / "value_head.safetensors").exists()
    assert torch.equal(enc_before, next(model.encoder.parameters()).detach())      # the world model stays frozen
    again = WorldModelArchitecture(_blueprint())
    from safetensors.torch import load_file
    again.load_state_dict(load_file(out["weights_path"]))                          # standard world-model files


def test_ppo_stop_and_resume_continues_the_run(tmp_path):
    from safetensors.torch import load_file

    from latentflow.architect.world_model_rl import train_policy_in_environment

    fac = _toy_factory(tmp_path, batch=16)
    kw = dict(rollout_steps=16, minibatch=64, ppo_epochs=1, eval_every=2, eval_steps=20)
    calls = {"n": 0}

    def stop_after_two():
        calls["n"] += 1
        return calls["n"] >= 2
    model = WorldModelArchitecture(_blueprint())
    first = train_policy_in_environment(model, fac, tmp_path / "rl", iterations=10, should_stop=stop_after_two, **kw)
    assert first["iterations"] == 2
    last = tmp_path / "rl" / "checkpoints" / "last"
    assert (last / "rl_state.pt").exists() and (last / "value_head.safetensors").exists()
    saved_policy = {k: v for k, v in load_file(str(last / "model.safetensors")).items() if k.startswith("policy")}
    fresh = WorldModelArchitecture(_blueprint())                       # a new model: resume brings the weights back
    seen = []
    out = train_policy_in_environment(fresh, fac, tmp_path / "rl", iterations=4, resume="last",
                                      on_metrics=lambda m: seen.append(m["step"]), **kw)
    assert out["iterations"] == 4 and seen[0] == 3                     # counting continues
    assert saved_policy and any(not torch.equal(v, fresh.state_dict()[k].cpu()) for k, v in saved_policy.items())
    with pytest.raises(RuntimeError):
        train_policy_in_environment(WorldModelArchitecture(_blueprint()), fac, tmp_path / "rl", iterations=4, resume="last", **kw)


def test_builtin_forage_arena_expert_beats_random():
    import torch

    from latentflow.engine.environments import EnvironmentFactory, rollout

    fac = EnvironmentFactory("latentflow.environments.forage:ForageArena", {"rays": 16}, batch=32, seed=1, device="cpu")
    info = fac.describe()
    assert info["observations"] == {"vision": 32, "body": 2} and info["has_expert"]
    expert = rollout(fac, None, steps=300, driver="expert", seed=1)["environment"]["goals_per_min"]
    env = fac.make()
    env.reset()
    for _ in range(300):
        env.step(torch.rand(32, 2) * 2 - 1)
    assert expert > 5 * max(0.05, env.summary()["goals_per_min"])


def test_agent_templates_use_registered_nodes():
    import latentflow.nodes  # noqa: F401
    from latentflow.core.registry import NodeRegistry

    root = Path(__file__).resolve().parents[2] / "templates"
    for name in ("44_model_architect_agent_world_model.json", "45_agent_environment_record_episodes.json",
                 "46_agent_environment_ppo.json"):
        t = json.loads((root / name).read_text())
        ids = {n["id"] for n in t["nodes"]}
        for n in t["nodes"]:
            assert NodeRegistry.get(n["type"]) is not None, (name, n["type"])
        for e in t["edges"]:
            assert e["source"] in ids and e["target"] in ids, (name, e)
