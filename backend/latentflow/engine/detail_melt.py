"""Makes a sharp clip look like the output of a video model that ran on merged (coarser) tokens.

Measured on pairs of clips from MiniMax-H3, with native and with 1x4x4 tokens in the middle blocks: detail of every size
keeps its energy, so nothing is blurred. Large shapes stay in place and small detail is redrawn in the wrong place. So:

1. the frame is split into detail of 1, 2 and 4 px and a body with everything larger;
2. a random shift of deviation ``a`` leaves detail with the correlation ``sum(P exp(-w^2 a^2 / 2)) / sum(P)``, where ``P``
   is its power spectrum. ``a`` is solved so that this is the measured correlation, for still, slow and fast areas;
3. body and details follow smooth random fields that share most of their direction, so lines stay lines;
4. areas full of small detail (faces, text, hands) move more, and the fields travel with the motion of the clip;
5. optionally, patches of the picture crumble: a second field, a few pixels fine, tears edges and texture there;
6. optionally, fast textured areas get fine streaks along their motion, about 6 px apart, like a comb.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

SIZES = (1.0, 2.0, 4.0, 8.0)  # px; the last one stands for the body
SPEEDS = (0.5, 3.0, 9.0)  # px per frame: still, slow, fast
#: correlation with the sharp clip, per speed and size
MATCH = ((0.11, 0.36, 0.58, 0.74), (0.17, 0.33, 0.52, 0.73), (0.25, 0.42, 0.60, 0.77))
SHARE = 0.8  # how much of a shift comes from the next larger size
SMALL = 4  # motion and fields are worked out on a picture this many times smaller
LIFE = 24  # frames a random field lives
GRAIN = 5.0  # px, size of the crumbs
CRUMBLE = 3.0  # px a crumb moves where the picture crumbles most
STREAK = 8  # px a streak reaches to each side
STREAK_SPEED = (2.0, 8.0)  # px per frame: where streaks start, where they are complete


def blur(x: Tensor, sigma: float) -> Tensor:
    """Gaussian blur of (n, c, h, w)."""
    radius = min(max(1, math.ceil(3 * sigma)), min(x.shape[-2:]) - 1)
    line = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    line = (line / line.sum()).view(1, 1, 1, -1).expand(x.shape[1], 1, 1, -1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), line, groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), line.transpose(2, 3), groups=x.shape[1])


def split(x: Tensor) -> list[Tensor]:
    """Detail of 1, 2 and 4 px, then the body. They add up to ``x``."""
    levels = [x, *(blur(x, s) for s in SIZES[:-1])]
    return [a - b for a, b in zip(levels, levels[1:])] + [levels[-1]]


def _grid(h: int, w: int, device: torch.device) -> Tensor:
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack((x, y)).float()[None]


def sample(x: Tensor, at: Tensor, mode: str = "bicubic") -> Tensor:
    """``x`` read at pixel positions ``at`` (n, 2, h, w)."""
    size = torch.tensor([x.shape[-1] - 1, x.shape[-2] - 1], device=x.device, dtype=at.dtype).clamp(min=1)
    return F.grid_sample(x, at.permute(0, 2, 3, 1) / size * 2 - 1, mode=mode, padding_mode="reflection", align_corners=True)


def shifts(gray: Tensor) -> Tensor:
    """Deviation in px (speeds, sizes) that gives the measured correlations on this picture (1, 1, h, w)."""
    h, w = gray.shape[-2:]
    window = torch.hann_window(h, device=gray.device)[:, None] * torch.hann_window(w, device=gray.device)
    levels = [gray, *(blur(gray, s) for s in SIZES)]
    wy = torch.fft.fftfreq(h, device=gray.device)[:, None] * 2 * math.pi
    wx = torch.fft.rfftfreq(w, device=gray.device) * 2 * math.pi
    omega = wy**2 + wx**2
    amounts = torch.cat((torch.zeros(1), torch.logspace(-1, 1.4, 60))).to(gray.device)
    columns = []
    for i in range(len(SIZES)):
        power = torch.fft.rfft2((levels[i] - levels[i + 1])[0, 0] * window).abs() ** 2
        kept = torch.stack([(power * torch.exp(-0.5 * omega * a**2)).sum() for a in amounts]) / power.sum().clamp(min=1e-9)
        columns.append(torch.stack([amounts[int((kept - row[i]).abs().argmin())] for row in MATCH]))
    return torch.stack(columns, dim=1)


def motion_back(small: Tensor, levels: int = 5, rounds: int = 4) -> Tensor:
    """Where each pixel was in the previous frame, as an offset (n, 2, h, w). Pyramidal Lucas-Kanade; frame 0 copies frame 1."""
    n, _, h, w = small.shape
    if n < 2:
        return small.new_zeros(n, 2, h, w)
    now, before = small[1:], small[:-1]
    flow = None
    for level in reversed(range(levels)):
        size = (max(16, h >> level), max(16, w >> level))
        a, b = (F.interpolate(x, size, mode="area") if level else x for x in (now, before))
        grid = _grid(*a.shape[-2:], a.device)
        if flow is None:
            flow = a.new_zeros(n - 1, 2, *a.shape[-2:])
        else:
            scale = torch.tensor([a.shape[-1] / flow.shape[-1], a.shape[-2] / flow.shape[-2]], device=a.device).view(1, 2, 1, 1)
            flow = F.interpolate(flow, a.shape[-2:], mode="bilinear", align_corners=False) * scale
        for _ in range(rounds):
            moved = sample(b, grid + flow, "bilinear")
            gx = (F.pad(moved, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(moved, (1, 1, 0, 0), mode="replicate")[..., :-2]) / 2
            gy = (F.pad(moved, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(moved, (0, 0, 1, 1), mode="replicate")[..., :-2, :]) / 2
            gt = a - moved
            xx, yy, xy, xt, yt = blur(torch.cat((gx * gx, gy * gy, gx * gy, gx * gt, gy * gt), 1), 3.0).split(1, 1)
            xx, yy = xx + 1e-4, yy + 1e-4  # pixels are 0..1
            det = xx * yy - xy * xy
            flow = blur(flow + torch.cat((yy * xt - xy * yt, xx * yt - xy * xt), 1).div(det).clamp(-2, 2), 1.0)
    return torch.cat((flow[:1], flow))


class Fields:
    """Smooth random fields of unit deviation that travel with the motion; two generations take turns, so none ends abruptly."""

    def __init__(self, h: int, w: int, cells: list[float], generator: torch.Generator, device: torch.device) -> None:
        self.cells, self.generator, self.device = cells, generator, device
        self.grid = _grid(h, w, device)
        self.sets = [[self._new(), self.grid, 0], [self._new(), self.grid, LIFE // 2]]

    def _new(self) -> list[Tensor]:
        h, w = self.grid.shape[-2:]
        return [torch.randn(1, 2, int(h / c) + 6, int(w / c) + 6, generator=self.generator).to(self.device) for c in self.cells]

    def step(self, back: Tensor) -> None:
        for s in self.sets:
            s[2] += 1
            if s[2] >= LIFE:
                s[0], s[1], s[2] = self._new(), self.grid, 0
            else:
                s[1] = sample(s[1], self.grid + back, "bilinear")

    def read(self) -> list[Tensor]:
        ages = [math.sin(math.pi * (s[2] + 0.5) / LIFE) for s in self.sets]
        norm = math.hypot(*ages) * 0.74  # reading between the nodes lowers their deviation
        return [sum(a / norm * sample(s[0][i], s[1] / c + 1.5) for a, s in zip(ages, self.sets)) for i, c in enumerate(self.cells)]


def streaks(noise: Tensor, way: Tensor, grid: Tensor) -> Tensor:
    """Noise (1, 1, h, w) combed along the unit directions ``way``: lines about 6 px apart, of unit deviation."""
    lines = sum(sample(noise, grid + way * k, "bilinear") for k in range(-STREAK, STREAK + 1, 2))
    lines = blur(lines, 0.9) - blur(lines, 2.0)
    return lines / lines.std().clamp(min=1e-6)


def _between(speed: Tensor, values: Tensor) -> Tensor:
    """The three rows of ``values`` interpolated at each ``speed``."""
    a, b, c = SPEEDS
    low, high = ((speed - a) / (b - a)).clamp(0, 1), ((speed - b) / (c - b)).clamp(0, 1)
    return values[0] + (values[1] - values[0]) * low + (values[2] - values[1]) * high


@torch.no_grad()
def melt(frames: Tensor, strength: float = 1.0, seed: int = 0, crumble: float = 0.0, streak: float = 0.0, device: torch.device | str = "cpu") -> Tensor:
    """``frames`` (n, h, w, 3), uint8, on the CPU -> the same clip with its detail out of place.
    ``crumble`` adds torn, crumbling patches (1: as strong as in the worst parts of a clip made on merged tokens),
    ``streak`` adds lines along fast motion."""
    device = torch.device(device)
    if strength <= 0 and crumble <= 0 and streak <= 0:
        return frames.clone()
    n, h, w, _ = frames.shape
    if min(h, w) < 16 * SMALL:
        raise ValueError(f"Clips need at least {16 * SMALL} px on each side.")
    load = lambda i: frames[i : i + 1].to(device).permute(0, 3, 1, 2).float() / 255  # noqa: E731
    weights = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)
    size = (h // SMALL, w // SMALL)
    small = torch.cat([F.interpolate((load(i) * weights).sum(1, keepdim=True), size, mode="area") for i in range(n)])
    amounts = shifts((load(n // 2) * weights).sum(1, keepdim=True))
    back = motion_back(small)
    generator = torch.Generator("cpu").manual_seed(seed)
    cells = [max(20.0, 10 * float(amounts[:, i].max()), 2.5 * s) / SMALL for i, s in enumerate(SIZES)]
    fields = Fields(*size, [*cells, 90 / SMALL], generator, device)
    dust = Fields(*size, [GRAIN / SMALL, 60 / SMALL], torch.Generator("cpu").manual_seed(seed + 1), device) if crumble > 0 else None
    grid, near = _grid(h, w, device), _grid(*size, device)
    comb, sand = torch.Generator("cpu").manual_seed(seed + 2), None
    out, amount = torch.empty_like(frames), None
    for t in range(n):
        if t:
            fields.step(back[t : t + 1])
            if dust is not None:
                dust.step(back[t : t + 1])
        *noise, rank = fields.read()
        detail = torch.log(blur((small[t : t + 1] - blur(small[t : t + 1], 1.2)).abs(), 5.0) + 0.0016)
        detail = (detail - detail.mean()) / detail.std().clamp(min=1e-6)
        speed = back[t : t + 1].norm(dim=1, keepdim=True) * SMALL
        speed = blur(F.max_pool2d(speed, 5, 1, 2), 6.0)
        now = torch.cat([_between(speed, amounts[:, i]) for i in range(len(SIZES))], 1)
        now = now * torch.exp((0.35 * detail + 0.3 * rank[:, :1]).clamp(-1, 0.7))
        amount = now if amount is None else 0.75 * sample(amount, near + back[t : t + 1], "bilinear") + 0.25 * now
        crumbs = 0
        if dust is not None:
            grain, spots = dust.read()
            moving = ((speed - SPEEDS[0]) / (SPEEDS[1] - SPEEDS[0])).clamp(0, 1)
            torn = torch.sigmoid(3 * (spots[:, :1] + 0.5 * detail + 0.8 * moving - 0.7))  # patches, not everywhere
            crumbs = grain * blur(torn, 1.5) * CRUMBLE * crumble
        parts, unit, picture = split(load(t)), None, 0
        for i in reversed(range(len(SIZES))):  # from the body to the finest detail
            unit = noise[i] if unit is None else SHARE * unit + math.sqrt(1 - SHARE**2) * noise[i]
            shift = blur(unit * amount[:, i : i + 1] * strength, 2.0)  # motion edges would leave steps
            shift = shift + crumbs * (1.0 if i > 1 else 1.6)  # the finest detail scatters most
            shift = F.interpolate(shift, (h, w), mode="bicubic", align_corners=False)
            moved = sample(parts[i], grid + shift)
            if i < len(SIZES) - 1:  # reading between pixels softens fine detail: give its energy back
                moved = moved * (parts[i].pow(2).mean() / moved.pow(2).mean().clamp(min=1e-9)).sqrt().clamp(1, 1.5)
            picture = picture + moved
        if streak > 0:
            flow = F.interpolate(blur(back[t : t + 1], 3.0), (h, w), mode="bilinear", align_corners=False) * SMALL
            fresh = torch.randn(1, 1, h, w, generator=comb).to(device)
            # the lines stay with what moves, and slowly change
            sand = fresh if sand is None else 0.9 * sample(sand, grid + flow, "nearest") + math.sqrt(1 - 0.9**2) * fresh
            a, b = STREAK_SPEED
            place = ((speed - a) / (b - a)).clamp(0, 1) * torch.sigmoid(5 * (rank[:, 1:2] + 0.6 * detail - 0.35))  # short patches
            place = F.interpolate(blur(place, 2.0), (h, w), mode="bilinear", align_corners=False)
            luma = (picture * weights).sum(1, keepdim=True)
            contrast = blur((luma - blur(luma, 4.0)).abs(), 5.0).clamp(max=0.05)
            lines = streaks(sand, flow / flow.norm(dim=1, keepdim=True).clamp(min=1e-3), grid)
            picture = picture + lines * place * contrast * 1.5 * streak
        out[t] = (picture[0].permute(1, 2, 0).clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    return out
