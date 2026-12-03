"""The LTX-2.5 audio encoder: a log-mel spectrogram (16 kHz, 64 bands, 100 frames per second) through causal 2D
convolutions, 4x down in time and bands. 25 latent steps per second, 8 channels x 16 bands."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.ltx2.positions import AUDIO_HOP, AUDIO_RATE

N_FFT, MEL_BANDS = 1024, 64
LATENT_CHANNELS, LATENT_BANDS = 8, 16


def _to_mel(hz: Tensor) -> Tensor:
    """The Slaney scale: linear up to 1 kHz, logarithmic above."""
    step = math.log(6.4) / 27.0
    return torch.where(hz < 1000.0, hz / (200.0 / 3), 15.0 + torch.log(hz.clamp(min=1000.0) / 1000.0) / step)


def _to_hz(mel: Tensor) -> Tensor:
    step = math.log(6.4) / 27.0
    return torch.where(mel < 15.0, mel * (200.0 / 3), 1000.0 * torch.exp(step * (mel - 15.0)))


def mel_filters(device: torch.device) -> Tensor:
    """(513, 64) area normalised triangles."""
    bins = torch.linspace(0, AUDIO_RATE / 2, N_FFT // 2 + 1, dtype=torch.float64)
    top = _to_mel(torch.tensor(AUDIO_RATE / 2, dtype=torch.float64))
    edges = _to_hz(torch.linspace(0.0, float(top), MEL_BANDS + 2, dtype=torch.float64))
    slopes = edges[None, :] - bins[:, None]
    widths = edges[1:] - edges[:-1]
    bank = torch.minimum(-slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:]).clamp(min=0)
    return (bank * (2.0 / (edges[2:] - edges[:-2]))).float().to(device)


def log_mel(waveform: Tensor) -> Tensor:
    """(2, samples) at 16 kHz -> (1, 2, frames, 64)."""
    window = torch.hann_window(N_FFT, device=waveform.device)
    spectrum = torch.stft(waveform.float(), N_FFT, hop_length=AUDIO_HOP, win_length=N_FFT, window=window, center=True,
                          pad_mode="reflect", return_complex=True).abs()
    mel = torch.log((mel_filters(waveform.device).t() @ spectrum).clamp(min=1e-5))
    return mel.permute(0, 2, 1)[None]


def _norm(x: Tensor) -> Tensor:
    return x / torch.sqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-6)


class CausalConv(nn.Module):
    """Convolution that never looks ahead in time (the first spatial axis)."""

    def __init__(self, inputs: int, outputs: int, kernel: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel)
        side = kernel - 1
        self.padding = (side // 2, side - side // 2, side, 0)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, self.padding))


class ResnetBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.conv1, self.conv2 = CausalConv(inputs, outputs), CausalConv(outputs, outputs)
        if inputs != outputs:
            self.nin_shortcut = CausalConv(inputs, outputs, kernel=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv2(F.silu(_norm(self.conv1(F.silu(_norm(x))))))
        return (self.nin_shortcut(x) if hasattr(self, "nin_shortcut") else x) + h


class Downsample(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (0, 1, 2, 0)))


class _Encoder(nn.Module):
    def __init__(self, base: int, multipliers: tuple[int, ...], blocks: int) -> None:
        super().__init__()
        self.conv_in = CausalConv(2, base)
        self.down = nn.ModuleList()
        width = base
        for index, multiplier in enumerate(multipliers):
            level = nn.Module()
            level.block = nn.ModuleList()
            for _ in range(blocks):
                level.block.append(ResnetBlock(width, base * multiplier))
                width = base * multiplier
            if index < len(multipliers) - 1:
                level.downsample = Downsample(width)
            self.down.append(level)
        self.mid = nn.Module()
        self.mid.block_1, self.mid.block_2 = ResnetBlock(width, width), ResnetBlock(width, width)
        self.conv_out = CausalConv(width, 2 * LATENT_CHANNELS)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for level in self.down:
            for block in level.block:
                h = block(h)
            if hasattr(level, "downsample"):
                h = level.downsample(h)
        h = self.mid.block_2(self.mid.block_1(h))
        return self.conv_out(F.silu(_norm(h)))


class _Statistics(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        for name in ("std-of-means", "mean-of-means"):
            self.register_parameter(name, nn.Parameter(torch.zeros(size), requires_grad=False))


class AudioEncoder(nn.Module):
    def __init__(self, base: int = 128, multipliers: tuple[int, ...] = (1, 2, 4), blocks: int = 2) -> None:
        super().__init__()
        self.encoder = _Encoder(base, multipliers, blocks)
        self.per_channel_statistics = _Statistics(LATENT_CHANNELS * LATENT_BANDS)

    def forward(self, mel: Tensor) -> Tensor:
        """(B, 2, frames, 64) log-mel -> tokens (B, steps, 128), normalised."""
        means = self.encoder(mel)[:, :LATENT_CHANNELS]
        tokens = means.permute(0, 2, 1, 3).flatten(2)
        statistics = self.per_channel_statistics
        return (tokens - getattr(statistics, "mean-of-means").to(tokens)) / getattr(statistics, "std-of-means").to(tokens)
