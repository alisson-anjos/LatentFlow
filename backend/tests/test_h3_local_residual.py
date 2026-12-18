import torch
from latentflow.models.minimax_h3.local_residual import LocalReferenceResidual


def test_local():
    torch.manual_seed(7)
    a = LocalReferenceResidual(64, 16, 8)
    h = torch.randn(60, 64)
    picture = torch.randn(64)
    features = torch.randn(20, 16)
    vis = torch.zeros(20)
    vis[[1, 8, 11]] = 1.0

    def call():
        return a(h, 5, 40, 60, picture, features, vis)

    assert torch.equal(call(), h)
    call()[:40].sum().backward()
    assert a.up.weight.grad.abs().max() == 0
    a.zero_grad()
    call()[41].square().sum().backward()
    assert a.up.weight.grad.abs().max() > 0
    with torch.no_grad():
        a.up.weight.normal_()
    assert (call() != h).any(1).nonzero().flatten().tolist() == [41, 48, 51]
    vis.zero_()
    assert torch.equal(call(), h)


def test_real_h3_width():
    from latentflow.models.minimax_h3.video_transformer import VideoConfig

    cfg = VideoConfig()
    a = LocalReferenceResidual()
    x = torch.randn(11, cfg.width)
    assert sum(p.numel() for p in a.parameters()) == 720896
    h = a(
        x,
        2,
        7,
        11,
        x[:2].mean(0),
        torch.randn(4, 1024),
        torch.tensor([0.0, 1.0, 0.5, 0.0]),
    )
    assert torch.equal(h, x)
    h.square().mean().backward()
    assert a.up.weight.grad.abs().max() > 0


def test_checkpointed_branch_with_audio_gap():
    from latentflow.models.minimax_h3 import video_sequence as seq
    from latentflow.models.minimax_h3.video_transformer import (
        VideoConfig,
        VideoTransformer,
    )

    torch.manual_seed(9)
    cfg = VideoConfig(
        layers=2,
        refiner_layers=1,
        width=64,
        heads=2,
        head_dim=128,
        hidden=32,
        text_dim=16,
        time_grid=9,
    )
    model = VideoTransformer(cfg).requires_grad_(False)
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.1)
    model.gradient_checkpointing = True
    branch = LocalReferenceResidual(width=64, feature_dim=16, rank=4)
    model.blocks[0].local_residual = branch
    refs = [seq.Reference("image", (1, 4, 4)), seq.Reference("video", (2, 4, 4))]
    plan = seq.packed_sequence(
        torch.ones(2, dtype=torch.long), (2, 4, 4), 3, torch.device("cpu"), [], refs
    )
    args = (
        torch.randn(20, 96),
        torch.randn(6, 32),
        torch.randn(2, 16),
        plan,
        torch.tensor([0.5]),
        torch.zeros(plan.rows, dtype=torch.long),
    )
    start, src, dst = (int(plan.video_rows[i]) for i in (0, 4, 12))
    assert dst > src + 8
    local = (start, src, dst, dst + 8, torch.randn(8, 16), torch.ones(8))
    base = model(*args)[0]
    out = model(*args, local=local)[0]
    torch.testing.assert_close(base, out)
    out[-8:].square().mean().backward()
    assert branch.up.weight.grad.abs().max() > 0
    assert all(p.grad is None for p in model.blocks[1].parameters())


def test_local_source_track(tmp_path, monkeypatch):
    import pytest
    from PIL import Image
    from safetensors.torch import save_file
    from latentflow.engine.data_pipeline import Item
    from latentflow.engine.video import write_video
    from latentflow.training.backends.minimax_h3_video import MiniMaxH3VideoBackend

    model = MiniMaxH3VideoBackend(
        {"architecture": "MiniMax-H3-Video-Ref2VA", "h3_local_residual": True},
        torch.device("cpu"),
    )
    monkeypatch.setattr(
        model, "encode_frames", lambda frames: torch.zeros(1, 24, 2, 4, 4)
    )
    monkeypatch.setattr(
        model, "encode_image", lambda image: torch.zeros(1, 24, 1, 4, 4)
    )
    monkeypatch.setattr(model, "_prompt", lambda segments: {})
    pic = Image.new("RGB", (64, 64))
    pic.save(tmp_path / "ref.png")
    for name in ("target", "source"):
        write_video(tmp_path / f"{name}.mp4", [pic] * 5, 24)
    item = Item(
        tmp_path / "target.mp4",
        bucket=(64, 64),
        frames=5,
        guides=(tmp_path / "source.mp4", tmp_path / "ref.png"),
    )
    track = tmp_path / "track" / "target.safetensors"
    track.parent.mkdir()
    for active in (False, True):
        save_file(
            {
                "features": torch.randn(2, 2, 2, 1024),
                "visibility": torch.full((2, 2, 2), float(active)),
            },
            str(track),
        )
        if not active:
            with pytest.raises(ValueError, match="source track"):
                model.encode_item(item, "Replace in <Video 1> using <Picture 1>.")
        else:
            _, cond, refs, _ = model.encode_item(
                item, "Replace in <Video 1> using <Picture 1>."
            )
            assert [r["ref"].kind for r in refs] == ["image", "video"]
            assert cond["visibility"].sum() == 8
