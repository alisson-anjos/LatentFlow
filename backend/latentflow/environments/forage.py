"""ForageArena: a small batched 2D world to try agent training end to end (templates 44-46).

Every row is one agent in a square arena with a few round obstacles and one goal. The agent sees through a fan of
rays (what each ray hits first: the goal, an obstacle or the arena edge, and how near), feels its own speed and
turn, and acts with (speed, turn) in [-1, 1]. Reaching the goal scores and moves the goal. The expert steers to the
goal around obstacles, so episodes can be recorded for imitation and DAgger, and the reward drives PPO.

    plugin "latentflow.environments.forage:ForageArena", options {"rays": 32, "obstacles": 4}
"""
from __future__ import annotations

import math

import torch


class ForageArena:
    action_dim = 2
    dt = 0.1

    def __init__(self, batch: int, seed: int, device: str = "cuda", rays: int = 32, obstacles: int = 4,
                 fov_deg: float = 180.0, view: float = 1.5, goal_radius: float = 0.08, speed: float = 0.4):
        self.B, self.seed, self.dev = int(batch), int(seed), device
        self.R, self.K, self.fov, self.view = int(rays), int(obstacles), math.radians(fov_deg), float(view)
        self.goal_r, self.vmax, self.turn_rate = float(goal_radius), float(speed), 2.5
        self.obs_r = 0.12
        self.episode = 0
        self.reset()

    # -- world ----------------------------------------------------------------------------------------
    def _free(self, n: int) -> torch.Tensor:
        """(B, n, 2) random points inside the arena, away from the obstacles."""
        p = torch.empty(self.B, n, 2, device=self.dev).uniform_(-0.85, 0.85, generator=None)
        for _ in range(8):
            if self.K == 0:
                break
            d = (p[:, :, None] - self.obs[:, None]).norm(dim=-1).min(-1).values
            bad = d < self.obs_r + 0.1
            p = torch.where(bad[..., None], torch.empty_like(p).uniform_(-0.85, 0.85), p)
        return p

    def reset(self) -> None:
        torch.manual_seed(self.seed * 7919 + self.episode)
        self.episode += 1
        self.obs = torch.empty(self.B, self.K, 2, device=self.dev).uniform_(-0.7, 0.7)
        self.pos = self._free(1)[:, 0]
        self.goal = self._free(1)[:, 0]
        self.yaw = torch.rand(self.B, device=self.dev) * 2 * math.pi
        self.body = torch.zeros(self.B, 2, device=self.dev)
        self.hits = torch.zeros(self.B, device=self.dev)
        self.n = 0

    def _rays(self):
        """Per ray: distance to the first thing hit and what it is (0 edge, 1 obstacle, 2 goal)."""
        ang = self.yaw[:, None] + torch.linspace(-self.fov / 2, self.fov / 2, self.R, device=self.dev)[None]
        u = torch.stack([torch.cos(ang), torch.sin(ang)], -1)                          # (B, R, 2)
        p = self.pos[:, None]
        # arena edge (square [-1, 1])
        t_edge = torch.full(ang.shape, 1e9, device=self.dev)
        for axis in (0, 1):
            for wall in (-1.0, 1.0):
                den = u[..., axis]
                t = (wall - p[..., axis]) / torch.where(den.abs() < 1e-6, torch.full_like(den, 1e-6), den)
                t_edge = torch.where((t > 0) & (t < t_edge), t, t_edge)
        best, kind = t_edge, torch.zeros_like(t_edge)

        def discs(centres, radius):
            d = centres[:, None] - p[:, :, None]                                      # (B, 1|R, M, 2)
            tc = (d * u[:, :, None]).sum(-1)
            h2 = (d * d).sum(-1) - tc * tc
            t0 = tc - torch.sqrt((radius ** 2 - h2).clamp(min=0))
            return torch.where((h2 < radius ** 2) & (t0 > 0), t0, torch.full_like(t0, 1e9)).min(-1).values
        if self.K:
            t_obs = discs(self.obs, self.obs_r)
            kind = torch.where(t_obs < best, torch.ones_like(kind), kind)
            best = torch.minimum(best, t_obs)
        t_goal = discs(self.goal[:, None], self.goal_r)
        kind = torch.where(t_goal < best, torch.full_like(kind, 2.0), kind)
        best = torch.minimum(best, t_goal)
        return best, kind

    # -- contract ---------------------------------------------------------------------------------------
    def observe(self) -> dict[str, torch.Tensor]:
        t, kind = self._rays()
        near = (1 - t / self.view).clamp(0, 1)
        vision = torch.cat([near * (kind == 2), near * (kind != 2)], 1)              # goal channel, obstacle channel
        return {"vision": vision, "body": self.body.clone()}

    def _bearing(self, v: torch.Tensor) -> torch.Tensor:
        b = torch.atan2(v[:, 1], v[:, 0]) - self.yaw
        return torch.atan2(torch.sin(b), torch.cos(b))

    def expert(self) -> torch.Tensor:
        """Head for the goal; obstacles ahead push the heading away (a simple potential field)."""
        to_goal = self.goal - self.pos
        push = torch.zeros_like(to_goal)
        if self.K:
            d = self.pos[:, None] - self.obs
            dist = d.norm(dim=-1, keepdim=True).clamp(min=1e-3)
            push = (d / dist * (0.35 / dist - 1).clamp(min=0) ** 2).sum(1)
        b = self._bearing(to_goal / to_goal.norm(dim=1, keepdim=True).clamp(min=1e-6) + 0.6 * push)
        speed = torch.where(torch.cos(b) > 0.5, 1.0, -0.6)
        return torch.stack([speed, (2.0 * b).clamp(-1, 1)], 1)

    def step(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        a = action.clamp(-1, 1)
        pos0, yaw0 = self.pos.clone(), self.yaw.clone()
        self.yaw = self.yaw + self.turn_rate * a[:, 1] * self.dt
        v = self.vmax * (0.5 + 0.5 * a[:, 0])
        new = (self.pos + self.dt * v[:, None] * torch.stack([torch.cos(self.yaw), torch.sin(self.yaw)], 1)).clamp(-0.97, 0.97)
        if self.K:
            blocked = ((new[:, None] - self.obs).norm(dim=-1) < self.obs_r + 0.03).any(1)
            new = torch.where(blocked[:, None], self.pos, new)
        self.pos = new
        dyaw = torch.atan2(torch.sin(self.yaw - yaw0), torch.cos(self.yaw - yaw0))
        self.body = torch.stack([(self.pos - pos0).norm(dim=1) / (self.vmax * self.dt), dyaw / (self.turn_rate * self.dt)], 1)
        hit = (self.goal - self.pos).norm(dim=1) < self.goal_r + 0.04
        self.hits += hit.float()
        self.n += 1
        if bool(hit.any()):
            self.goal = torch.where(hit[:, None], self._free(1)[:, 0], self.goal)
        to_goal = self.goal - self.pos
        probe = torch.stack([torch.cos(self._bearing(to_goal)), torch.sin(self._bearing(to_goal)), to_goal.norm(dim=1)], 1)
        return {"reward": hit.float(), "goal": hit.float(), "probe": probe}

    def summary(self) -> dict[str, float]:
        return {"goals_per_min": float(self.hits.mean()) * 60.0 / max(1e-9, self.n * self.dt)}
