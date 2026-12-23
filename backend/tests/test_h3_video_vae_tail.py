"""The last clip of a video is encoded without the repeated frames whose latent steps are dropped."""

import pytest
import torch

from latentflow.models.minimax_h3.video_vae import CLIP, DROPPED, LATENT_CHANNELS, VideoAutoEncoder, latent_steps


def _padded(vae: VideoAutoEncoder, x: torch.Tensor) -> torch.Tensor:
    """What the released pipeline computes."""
    if x.shape[2] % CLIP:
        x = torch.cat((x, x[:, :, -1:].repeat(1, 1, (-x.shape[2]) % CLIP, 1, 1)), dim=2)
    moments = torch.cat([vae._moments(x[:, :, i : i + CLIP]) for i in range(0, x.shape[2], CLIP)], dim=2)
    return moments[:, :LATENT_CHANNELS, :-DROPPED]


@pytest.mark.parametrize("frames", [5, 22, 39, 17, 20])
@torch.no_grad()
def test_same_latent_as_the_padded_clip(frames: int) -> None:
    torch.manual_seed(0)
    vae = VideoAutoEncoder(widths=(32, 32, 32, 32, 32, 32), blocks=1, decoder_layers=1, decoder_width=64).eval()
    x = torch.randn(1, 3, frames, 64, 64)
    latent = vae.encode_video(x)
    torch.testing.assert_close(latent, _padded(vae, x), atol=1e-5, rtol=1e-4)
    if frames % CLIP == 5:
        assert latent.shape[2] == latent_steps(frames)
