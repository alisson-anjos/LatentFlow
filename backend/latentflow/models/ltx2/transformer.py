"""The LTX-2.5 audio-video transformer: two streams with their own self and text attention, exchanging
information through audio-video cross attention in every block."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.ltx2.connector import Connector
from latentflow.models.ltx2.layers import Angles, Attention, FeedForward, SharedModulation, angles, rms

TIME_SCALE = 1000.0


@dataclass(frozen=True)
class LtxConfig:
    layers: int = 48
    heads: int = 32
    head_dim: int = 128
    audio_head_dim: int = 64
    channels: int = 128
    max_positions: tuple[int, ...] = (20, 2048, 2048)
    audio_max_positions: tuple[int, ...] = (20,)
    connector_layers: int = 8
    registers: int = 128

    @property
    def width(self) -> int:
        return self.heads * self.head_dim

    @property
    def audio_width(self) -> int:
        return self.heads * self.audio_head_dim


class Block(nn.Module):
    def __init__(self, c: LtxConfig) -> None:
        super().__init__()
        v, a, heads = c.width, c.audio_width, c.heads
        self.attn1 = Attention(v, heads, c.head_dim)
        self.attn2 = Attention(v, heads, c.head_dim, context=v)
        self.ff = FeedForward(v, bias=False)  # only the video feed forward has no bias
        self.audio_attn1 = Attention(a, heads, c.audio_head_dim)
        self.audio_attn2 = Attention(a, heads, c.audio_head_dim, context=a)
        self.audio_ff = FeedForward(a)
        self.audio_to_video_attn = Attention(v, heads, c.audio_head_dim, context=a)  # video asks, sound answers
        self.video_to_audio_attn = Attention(a, heads, c.audio_head_dim, context=v)
        self.scale_shift_table = nn.Parameter(torch.zeros(9, v))
        self.audio_scale_shift_table = nn.Parameter(torch.zeros(9, a))
        self.scale_shift_table_a2v_ca_video = nn.Parameter(torch.zeros(5, v))
        self.scale_shift_table_a2v_ca_audio = nn.Parameter(torch.zeros(5, a))
        self.prompt_scale_shift_table = nn.Parameter(torch.zeros(2, v))
        self.audio_prompt_scale_shift_table = nn.Parameter(torch.zeros(2, a))

    @staticmethod
    def _values(table: Tensor, shared: Tensor) -> tuple[Tensor, ...]:
        """``table`` (n, width) plus ``shared`` (batch, tokens, n, width) -> n tensors (batch, tokens, width)."""
        return (table[None, None].to(shared.dtype) + shared).unbind(dim=2)

    @staticmethod
    def _self(x: Tensor, attention: Attention, values: tuple[Tensor, ...], positions: Angles) -> Tensor:
        shift, scale, gate = values[0:3]
        return x + attention((rms(x) * (1 + scale) + shift).to(x.dtype), positions=positions) * gate

    def _text(self, x: Tensor, attention: Attention, values: tuple[Tensor, ...], context: Tensor,
              prompt_table: Tensor, prompt: Tensor) -> Tensor:
        shift, scale, gate = values[6:9]
        context_shift, context_scale = self._values(prompt_table, prompt)
        source = (context * (1 + context_scale) + context_shift).to(x.dtype)
        return x + attention((rms(x) * (1 + scale) + shift).to(x.dtype), context=source) * gate

    @staticmethod
    def _feed(x: Tensor, feed: FeedForward, values: tuple[Tensor, ...]) -> Tensor:
        shift, scale, gate = values[3:6]
        return x + feed((rms(x) * (1 + scale) + shift).to(x.dtype)) * gate

    def forward(self, vx: Tensor, ax: Tensor, v: "Stream", a: "Stream") -> tuple[Tensor, Tensor]:
        video_values = self._values(self.scale_shift_table, v.modulation)
        audio_values = self._values(self.audio_scale_shift_table, a.modulation)
        vx = self._self(vx, self.attn1, video_values, v.positions)
        vx = self._text(vx, self.attn2, video_values, v.context, self.prompt_scale_shift_table, v.prompt)
        ax = self._self(ax, self.audio_attn1, audio_values, a.positions)
        ax = self._text(ax, self.audio_attn2, audio_values, a.context, self.audio_prompt_scale_shift_table, a.prompt)

        video_norm, audio_norm = rms(vx), rms(ax)
        video_cross = self._values(self.scale_shift_table_a2v_ca_video[:4], v.cross)
        audio_cross = self._values(self.scale_shift_table_a2v_ca_audio[:4], a.cross)
        (video_gate,) = self._values(self.scale_shift_table_a2v_ca_video[4:], v.gate)
        (audio_gate,) = self._values(self.scale_shift_table_a2v_ca_audio[4:], a.gate)
        mix = lambda x, scale, shift: (x * (1 + scale) + shift).to(x.dtype)
        heard = self.audio_to_video_attn(mix(video_norm, *video_cross[0:2]), context=mix(audio_norm, *audio_cross[0:2]),
                                         positions=v.cross_positions, key_positions=a.cross_positions)
        seen = self.video_to_audio_attn(mix(audio_norm, *audio_cross[2:4]), context=mix(video_norm, *video_cross[2:4]),
                                        positions=a.cross_positions, key_positions=v.cross_positions)
        vx = vx + heard * video_gate
        ax = ax + seen * audio_gate
        return self._feed(vx, self.ff, video_values).to(vx.dtype), self._feed(ax, self.audio_ff, audio_values).to(ax.dtype)


@dataclass
class Stream:
    """Everything one stream needs in every block."""

    modulation: Tensor  # (batch, tokens, 9, width)
    prompt: Tensor  # (batch, 1, 2, width)
    cross: Tensor  # (batch, tokens, 4, width)
    gate: Tensor  # (batch, 1, 1, width)
    context: Tensor
    positions: Angles
    cross_positions: Angles
    embedded: Tensor


class LtxTransformer(nn.Module):
    def __init__(self, c: LtxConfig = LtxConfig()) -> None:
        super().__init__()
        self.config = c
        self.gradient_checkpointing = False
        self.gradient_checkpoint_blocks: int | None = None
        self.block_runner = None
        v, a = c.width, c.audio_width
        self.patchify_proj, self.audio_patchify_proj = nn.Linear(c.channels, v), nn.Linear(c.channels, a)
        self.adaln_single, self.audio_adaln_single = SharedModulation(v, 9), SharedModulation(a, 9)
        self.prompt_adaln_single, self.audio_prompt_adaln_single = SharedModulation(v, 2), SharedModulation(a, 2)
        self.av_ca_video_scale_shift_adaln_single = SharedModulation(v, 4)
        self.av_ca_audio_scale_shift_adaln_single = SharedModulation(a, 4)
        self.av_ca_a2v_gate_adaln_single = SharedModulation(v, 1)
        self.av_ca_v2a_gate_adaln_single = SharedModulation(a, 1)
        self.keyframes_abs_pos_embedding = nn.Parameter(torch.zeros(1, v))
        self.video_embeddings_connector = Connector(c.heads, c.head_dim, c.connector_layers, c.registers)
        self.audio_embeddings_connector = Connector(c.heads, c.audio_head_dim, c.connector_layers, c.registers)
        self.transformer_blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.scale_shift_table, self.audio_scale_shift_table = nn.Parameter(torch.zeros(2, v)), nn.Parameter(torch.zeros(2, a))
        self.proj_out, self.audio_proj_out = nn.Linear(v, c.channels), nn.Linear(a, c.channels)

    def _stream(self, positions: Tensor, times: Tensor, sigma: Tensor, other_sigma: Tensor, context: Tensor, width: int,
                head_dim: int, max_positions: tuple[int, ...], modules: tuple, dtype: torch.dtype) -> Stream:
        c = self.config
        shared, prompt, cross, gate = modules
        modulation, embedded = shared(times * TIME_SCALE, dtype)
        prompt_values, _ = prompt(sigma[:, None] * TIME_SCALE, dtype)
        cross_values, _ = cross(times * TIME_SCALE, dtype)
        gate_values, _ = gate(other_sigma[:, None] * TIME_SCALE, dtype)
        cross_max = (max(c.max_positions[0], c.audio_max_positions[0]),)
        return Stream(modulation, prompt_values, cross_values, gate_values, context.to(dtype),
                      angles(positions, width, c.heads, max_positions),
                      angles(positions[:, 0:1], c.audio_width, c.heads, cross_max), embedded)

    def forward(self, video: Tensor, video_positions: Tensor, video_times: Tensor, video_context: Tensor,
                audio: Tensor, audio_positions: Tensor, audio_times: Tensor, audio_context: Tensor, sigma: Tensor,
                keyframes: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``video`` / ``audio``: tokens (batch, n, 128). Positions: (batch, axes, n, 2) bounds (pixels / seconds).
        Times: noise level per token (batch, n); ``sigma``: (batch,). ``keyframes``: (batch, n, 1) marks the
        tokens of key frames. Returns the velocities of both token sets."""
        c = self.config
        dtype = self.patchify_proj.bias.dtype
        vx = self.patchify_proj(video.to(dtype))
        if keyframes is not None:
            vx = vx + (keyframes > 0).to(dtype) * self.keyframes_abs_pos_embedding.to(dtype)
        ax = self.audio_patchify_proj(audio.to(dtype))
        v = self._stream(video_positions, video_times, sigma, sigma, video_context, c.width, c.head_dim, c.max_positions,
                         (self.adaln_single, self.prompt_adaln_single, self.av_ca_video_scale_shift_adaln_single,
                          self.av_ca_a2v_gate_adaln_single), dtype)
        a = self._stream(audio_positions, audio_times, sigma, sigma, audio_context, c.audio_width, c.audio_head_dim,
                         c.audio_max_positions,
                         (self.audio_adaln_single, self.audio_prompt_adaln_single, self.av_ca_audio_scale_shift_adaln_single,
                          self.av_ca_v2a_gate_adaln_single), dtype)
        limit = self.gradient_checkpoint_blocks
        for idx, block in enumerate(self.transformer_blocks):
            call = block if self.block_runner is None else (lambda *args, block=block: self.block_runner(block, *args))
            if self.gradient_checkpointing and torch.is_grad_enabled() and (limit is None or idx < limit):
                vx, ax = checkpoint(call, vx, ax, v, a, use_reentrant=False)
            else:
                vx, ax = call(vx, ax, v, a)
        return (self._out(vx, self.scale_shift_table, v.embedded, self.proj_out),
                self._out(ax, self.audio_scale_shift_table, a.embedded, self.audio_proj_out))

    @staticmethod
    def _out(x: Tensor, table: Tensor, embedded: Tensor, project: nn.Linear) -> Tensor:
        values = table[None, None].to(x.dtype) + embedded[:, :, None]
        shift, scale = values[:, :, 0], values[:, :, 1]
        plain = nn.functional.layer_norm(x, (x.shape[-1],), eps=1e-6)
        return project((plain * (1 + scale) + shift).to(x.dtype))
