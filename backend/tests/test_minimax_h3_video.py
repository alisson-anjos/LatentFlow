from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from latentflow.engine.audio import load_audio
from latentflow.engine.video import load_clip, write_video
from latentflow.models.minimax_h3 import video_sequence as sequence
from latentflow.models.minimax_h3.video_transformer import VideoConfig, VideoTransformer
from latentflow.models.minimax_h3.video_vae import VideoAutoEncoder, latent_steps
from latentflow.models.qwen3_vl.preprocess import patchify, prepare_frames
from latentflow.training.backends.minimax_h3_video import fit_frames


def test_clip_lengths() -> None:
    assert [fit_frames(n) for n in (5, 21, 22, 49, 124)] == [5, 5, 22, 39, 124]
    assert latent_steps(39) == 12


def test_sequences_place_guides_on_the_video_clock() -> None:
    tags = torch.ones(3, dtype=torch.long)
    plan = sequence.packed_sequence(tags, (7, 4, 4), 5, torch.device("cpu"), [sequence.Guide(0, 1), sequence.Guide(21, 1)])
    assert plan.video_conditions == 8 and plan.video_rows.numel() == 8 + 7 * 4 and plan.audio_rows.numel() == 10
    refs = [sequence.Reference("image", (1, 4, 4)), sequence.Reference("audio", None, 3), sequence.Reference("video", (2, 4, 4), 4)]
    guided = sequence.packed_sequence(tags, (7, 4, 4), 5, torch.device("cpu"), [sequence.Guide(0, 7, 5)], refs)
    assert guided.video_conditions == 7 * 4 + 4 + 8 and guided.audio_conditions == 10 + 6 + 8
    target = guided.positions[guided.video_rows[guided.video_conditions :]]
    guide = guided.positions[guided.video_rows[: 7 * 4]]
    torch.testing.assert_close(guide, target)  # a guide from frame 0 sits exactly where the video is
    latent = torch.randn(1, 24, 3, 4, 6)
    torch.testing.assert_close(sequence.unpatchify_video(sequence.patchify_video(latent), 3, 4, 6), latent)


def test_tiny_video_models_run() -> None:
    torch.manual_seed(0)
    model = VideoTransformer(VideoConfig(layers=1, refiner_layers=1, width=64, heads=2, head_dim=128, hidden=32, text_dim=16, time_grid=9))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    plan = sequence.packed_sequence(torch.ones(2, dtype=torch.long), (2, 4, 4), 3, torch.device("cpu"), [sequence.Guide(0, 1)])
    video, sound = model(torch.randn(plan.video_rows.numel(), 96), torch.randn(plan.audio_rows.numel(), 32), torch.randn(2, 16),
                         plan, torch.tensor([0.5]), torch.zeros(plan.rows, dtype=torch.long))
    assert video.shape == (12, 96) and sound.shape == (6, 32)
    vae = VideoAutoEncoder(widths=(32, 32, 32, 32, 32, 32), blocks=1, decoder_layers=1, decoder_width=128)
    assert vae.encode_video(torch.randn(1, 3, 22, 64, 64)).shape == (1, 24, 7, 4, 4)
    assert vae.decode_video(torch.randn(1, 24, 7, 4, 4)).shape == (1, 3, 22, 64, 64)


def test_video_frames_are_paired_in_time() -> None:
    first, second = Image.new("RGB", (64, 64), (255, 0, 0)), Image.new("RGB", (64, 64), (0, 0, 255))
    (patches, grid), = prepare_frames([first, second], 4096, 4096 * 4)
    still, _ = patchify(torch.zeros(3, 64, 64))
    assert patches.shape == still.shape and grid == (4, 4)
    values = patches[0].reshape(3, 2, 16, 16)
    assert values[0, 0].mean() > 0.9 and values[0, 1].mean() < -0.9 and values[2, 1].mean() > 0.9


def test_clips_are_written_and_silence_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    write_video(path, [Image.new("RGB", (64, 64), (i * 20, 0, 0)) for i in range(6)], 24)
    assert len(load_clip(path, (64, 64), 5, 24)) == 5
    assert load_audio(path, 32000) is None


def test_training_pairs_sound_and_video_noise_like_the_sampler() -> None:
    import torch

    from latentflow.training.backends.minimax_h3_video import AUDIO_SHIFT, VIDEO_SHIFT, _schedule, sound_level_for

    video, sound = _schedule(12, VIDEO_SHIFT), _schedule(12, AUDIO_SHIFT)
    assert all(abs(sound_level_for(v) - s) < 1e-5 for v, s in zip(video, sound))
    assert sound_level_for(1.0) == 1.0 and sound_level_for(0.0) == 0.0 and isinstance(torch.tensor(1.0), torch.Tensor)
