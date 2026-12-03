from __future__ import annotations

import torch

from latentflow.models.ltx2.audio_vae import AudioEncoder, log_mel
from latentflow.models.ltx2.positions import audio_positions, video_positions
from latentflow.models.ltx2.transformer import LtxConfig, LtxTransformer
from latentflow.models.ltx2.video_vae import VideoEncoder
from latentflow.training.backends.ltx2 import Ltx2Backend


def test_clip_lengths_and_positions() -> None:
    assert [Ltx2Backend.fit_frames(n) for n in (1, 8, 9, 49, 50)] == [1, 1, 9, 49, 49]
    positions = video_positions(3, 2, 2, 24.0, torch.device("cpu"))
    assert positions.shape == (1, 3, 12, 2)
    torch.testing.assert_close(positions[0, 0, 0], torch.tensor([0.0, 1 / 24]))
    torch.testing.assert_close(audio_positions(3, torch.device("cpu"))[0, 0, 1], torch.tensor([0.01, 0.05]))


def test_tiny_models_run() -> None:
    torch.manual_seed(0)
    config = LtxConfig(layers=1, heads=2, head_dim=64, audio_head_dim=32, channels=8, connector_layers=1, registers=4)
    model = LtxTransformer(config)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    context = model.video_embeddings_connector(torch.randn(1, 3, 128))
    sound_context = model.audio_embeddings_connector(torch.randn(1, 3, 64))
    video, audio = model(torch.randn(1, 8, 8), video_positions(2, 2, 2, 24.0, torch.device("cpu")), torch.full((1, 8), 0.5), context,
                         torch.randn(1, 5, 8), audio_positions(5, torch.device("cpu")), torch.full((1, 5), 0.5), sound_context,
                         torch.tensor([0.5]))
    assert video.shape == (1, 8, 8) and audio.shape == (1, 5, 8)
    assert VideoEncoder(base=32, blocks=(1, ((1, 2, 2), 2), ((2, 2, 2), 2), ((2, 2, 2), 1), ((2, 1, 1), 1)))(
        torch.randn(1, 3, 9, 64, 64)).shape[2:] == (2, 2, 2)
    assert AudioEncoder(base=32)(log_mel(torch.randn(2, 8000))).shape[2] == 128
