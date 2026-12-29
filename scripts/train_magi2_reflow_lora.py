#!/usr/bin/env python3
"""Streaming 6-step Rectified Flow (Reflow) LoRA trainer for MAGI-2 W4A8 on a single GPU.

Trains activation-space LoRA adapters on top of frozen MAGI-2 W4A8 weights using CPU
activation checkpointing and frozen-MoE analytical reverse autograd across all 40 layers:
- Forward pass (``torch.no_grad``): saves per-layer input ``h_i`` and MoE ``routed_i`` on CPU BF16.
- Loss pass (with grad): ``PostAdapter(h_40)`` -> exact shifted video + audio Rectified Flow MSE.
- Reverse backward (layers 39..0): loads ONLY non-MoE weights dequantized to BF16 (0 MoE SSD reads!),
  recomputes layer ``i`` with autograd using saved ``routed_i`` + trainable FP32 LoRAs, and propagates
  ``grad_h`` back to layer 0.

Run ``--verify-only`` locally to test reverse-checkpointing gradients, loss reduction, safetensors
export, and ``ComfyUI-MAGI2-W4A8/backend/lora.py`` parity on a synthetic 2-layer model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

SIX_STEP_GRID = (1.0, 5.0 / 6.0, 4.0 / 6.0, 3.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0)


def _shift(t: float, shift: float) -> float:
    return (shift * t) / (1.0 + (shift - 1.0) * t)


def sample_reflow_timesteps(rng: random.Random, video_shift: float, audio_shift: float) -> tuple[float, float]:
    """75% continuous logit-normal u in [0.02, 0.98], 25% exact 6-step Euler grid."""
    if rng.random() < 0.25:
        u = rng.choice(SIX_STEP_GRID)
    else:
        z = rng.gauss(0.0, 1.0)
        u = 1.0 / (1.0 + math.exp(-z))
        u = min(0.98, max(0.02, u))
    return _shift(u, video_shift), _shift(u, audio_shift)


class LoRAAdapter(nn.Module):
    """Trainable FP32 LoRA matching MAGI-2 ``GroupedLinear`` (1 or M modalities)."""

    def __init__(self, in_features: int, out_features: int, num_modality: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / float(rank)
        if num_modality == 1:
            self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.lora_A = nn.Parameter(torch.empty(num_modality, rank, in_features, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(num_modality, out_features, rank, dtype=torch.float32))
            for m in range(num_modality):
                nn.init.kaiming_uniform_(self.lora_A[m], a=math.sqrt(5))

    def delta(self, x: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
        if x.shape[0] == 0:
            return torch.zeros(0, self.out_features, dtype=x.dtype, device=x.device)
        xf = x.float()
        if self.num_modality == 1:
            return (F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale).to(x.dtype)
        assert sizes is not None
        parts = []
        for m, rows in enumerate(xf.split(sizes)):
            if rows.shape[0]:
                parts.append(F.linear(F.linear(rows, self.lora_A[m]), self.lora_B[m]) * self.scale)
        return torch.cat(parts, dim=0).to(x.dtype) if parts else torch.zeros(0, self.out_features, dtype=x.dtype, device=x.device)


def save_lora_checkpoint(adapters: dict[str, LoRAAdapter], out_path: Path, rank: int, alpha: float, extra_meta: dict[str, str] | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for pfx, adp in sorted(adapters.items()):
        sd[f"{pfx}.lora_A"] = adp.lora_A.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        sd[f"{pfx}.lora_B"] = adp.lora_B.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    meta = {
        "model": "magi2",
        "method": "reflow_6step",
        "lora_rank": str(rank),
        "lora_alpha": str(alpha),
    }
    if extra_meta:
        meta.update(extra_meta)
    tmp = out_path.with_suffix(".safetensors.tmp")
    save_file(sd, str(tmp), metadata=meta)
    tmp.replace(out_path)


def _target_suffixes(is_moe: bool) -> tuple[str, ...]:
    if is_moe:
        return ("attention.linear_qkv", "attention.linear_proj", "mlp.shared_gate_up_proj", "mlp.shared_down_proj")
    return ("attention.linear_qkv", "attention.linear_proj", "mlp.gate_up_proj", "mlp.down_proj")


def _build_adapters(model: nn.Module, rank: int, alpha: float) -> dict[str, LoRAAdapter]:
    adapters: dict[str, LoRAAdapter] = {}
    for li, layer in enumerate(model.block.layers):
        is_moe = hasattr(layer.mlp, "moe_mlp")
        for sfx in _target_suffixes(is_moe):
            mod = layer.get_submodule(sfx)
            pfx = f"block.layers.{li}.{sfx}"
            adapters[pfx] = LoRAAdapter(
                in_features=int(mod.in_features),
                out_features=int(mod.out_features),
                num_modality=int(mod.num_modality),
                rank=rank,
                alpha=alpha,
            )
    return adapters


def _run_verify_only(node_dir: Path) -> int:
    """Synthetic 2-layer reverse-checkpointing gradient + loss-decrease + ComfyUI LoRA parity check."""
    sys.path.insert(0, str(node_dir.expanduser().resolve()))
    from backend.lora import apply_lora_delta, load_lora_entries  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    class _MiniGrouped(nn.Module):
        def __init__(self, in_f: int, out_f: int, n_mod: int) -> None:
            super().__init__()
            self.in_features, self.out_features, self.num_modality = in_f, out_f, n_mod
            self.weight = nn.Parameter(torch.randn(n_mod * out_f, in_f) * 0.08, requires_grad=False)

        def forward(self, x: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
            if self.num_modality == 1:
                return F.linear(x, self.weight)
            w = self.weight.view(self.num_modality, self.out_features, self.in_features)
            return torch.cat([F.linear(r, w[i]) for i, r in enumerate(x.split(sizes)) if r.shape[0]], dim=0)

    class _MiniLayer(nn.Module):
        def __init__(self, d: int, n_mod: int) -> None:
            super().__init__()
            self.proj1 = _MiniGrouped(d, d, n_mod)
            self.proj2 = _MiniGrouped(d, d, 1)

        def forward(self, h: torch.Tensor, sizes: list[int], adps: dict[str, LoRAAdapter], prefix: str, routed_const: torch.Tensor) -> torch.Tensor:
            p1 = self.proj1(h, sizes) + adps[f"{prefix}.proj1"].delta(h, sizes)
            h1 = F.silu(p1) + routed_const
            p2 = self.proj2(h1) + adps[f"{prefix}.proj2"].delta(h1)
            return h + p2

    d, n_mod = 32, 3
    sizes = [10, 4, 2]
    layers = nn.ModuleList([_MiniLayer(d, n_mod).to(device) for _ in range(2)])
    head = nn.Linear(d, 8, bias=False).to(device)
    for p in head.parameters():
        p.requires_grad_(False)

    adapters = {
        f"block.layers.{li}.proj1": LoRAAdapter(d, d, n_mod, rank=4, alpha=4.0).to(device)
        for li in range(2)
    }
    adapters.update({
        f"block.layers.{li}.proj2": LoRAAdapter(d, d, 1, rank=4, alpha=4.0).to(device)
        for li in range(2)
    })
    # Break B=0 symmetry after step 0; AdamW handles B=0 natively
    params = [p for adp in adapters.values() for p in adp.parameters()]
    opt = torch.optim.AdamW(params, lr=5e-2)

    x0 = torch.randn(sum(sizes), d, device=device)
    routed_consts = [torch.randn(sum(sizes), d, device=device) * 0.1 for _ in range(2)]
    target = torch.randn(sum(sizes), 8, device=device)

    losses: list[float] = []
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        # Forward with CPU activation checkpointing
        saved_h: list[torch.Tensor] = []
        with torch.no_grad():
            h = x0
            for li, lyr in enumerate(layers):
                saved_h.append(h.detach().cpu())
                h = lyr(h, sizes, adapters, f"block.layers.{li}", routed_consts[li])
            h_final_cpu = h.detach().cpu()

        # Loss at head
        h_last = h_final_cpu.to(device).requires_grad_(True)
        loss = F.mse_loss(head(h_last), target)
        loss.backward()
        losses.append(float(loss.item()))
        grad_h = h_last.grad.detach()

        # Reverse analytical layer-by-layer backward
        for li in reversed(range(len(layers))):
            h_in = saved_h[li].to(device).requires_grad_(True)
            h_out = layers[li](h_in, sizes, adapters, f"block.layers.{li}", routed_consts[li])
            h_out.backward(grad_h)
            grad_h = h_in.grad.detach()

        # Check every adapter received non-zero gradients after step 0 (once B moves from 0, A also gets grad)
        if step == 0:
            for k, adp in adapters.items():
                assert adp.lora_B.grad is not None and adp.lora_B.grad.abs().max() > 0, f"zero grad on {k}.lora_B"
        else:
            for k, adp in adapters.items():
                assert adp.lora_A.grad is not None and adp.lora_A.grad.abs().max() > 0, f"zero grad on {k}.lora_A"
                assert adp.lora_B.grad is not None and adp.lora_B.grad.abs().max() > 0, f"zero grad on {k}.lora_B"
        opt.step()

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

    # Export checkpoint & verify exact parity with ComfyUI backend/lora.py
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "test_lora.safetensors"
        save_lora_checkpoint(adapters, ckpt, rank=4, alpha=4.0)
        loaded = load_lora_entries([{"path": ckpt, "strength": 1.0}])
        for li, lyr in enumerate(layers):
            for sfx, num_m in (("proj1", n_mod), ("proj2", 1)):
                pfx = f"block.layers.{li}.{sfx}"
                mod = getattr(lyr, sfx)
                base = mod(x0, sizes) if num_m > 1 else mod(x0)
                ref = base + adapters[pfx].delta(x0, sizes if num_m > 1 else None)
                adp_dev = [(a.to(device), b.to(device), sc) for a, b, sc in loaded[pfx]]
                got = apply_lora_delta(base.to(torch.bfloat16), x0.to(torch.bfloat16), sizes if num_m > 1 else None, num_m, adp_dev)
                diff = float((got.float() - ref.detach().float()).abs().max())
                assert diff < 2.5e-2, f"LoRA parity mismatch at {pfx}: max_diff={diff}"
    print(f"[VERIFY-ONLY] OK! device={device} losses={[round(l, 5) for l in losses]} | ComfyUI lora.py parity OK!")
    return 0


def _attention_with_sinks_autograd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int, chunk_q: int = 1024) -> torch.Tensor:
    """Autograd-safe grouped-query attention with attention sinks."""
    S, H, D = q.shape
    G = k.shape[1]
    rep = H // G
    qv, kv, vv = q[:valid], k[:valid], v[:valid]
    scale = D**-0.5
    kh = kv.repeat_interleave(rep, dim=1).permute(1, 0, 2).float()
    vh = vv.repeat_interleave(rep, dim=1).permute(1, 0, 2).float()
    qh = qv.permute(1, 0, 2).float()
    kt = kh.transpose(-1, -2)
    sink_col = sinks.float().view(H, 1, 1)
    chunks = []
    for st in range(0, valid, chunk_q):
        en = min(st + chunk_q, valid)
        logits = torch.bmm(qh[:, st:en, :], kt) * scale
        max_l = torch.maximum(logits.amax(dim=-1, keepdim=True), sink_col)
        exp_l = torch.exp(logits - max_l)
        probs = exp_l / (exp_l.sum(dim=-1, keepdim=True) + torch.exp(sink_col - max_l))
        chunks.append(torch.bmm(probs, vh).permute(1, 0, 2).to(q.dtype))
    out = torch.cat(chunks, dim=0)
    return out if S == valid else torch.cat([out, q.new_zeros(S - valid, H, D)], dim=0)


def _query_gpu_telemetry() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        temp_s, pwr_s = [x.strip() for x in out.split(",")[:2]]
        return {"gpu_temp": float(temp_s), "gpu_power": float(pwr_s)}
    except Exception:
        return {}


class _StudioBridge:
    """Zero-dependency non-fatal live telemetry bridge into LatentFlow Studio's web UI."""

    def __init__(self, studio_url: str, tab_id: str, template_path: Path | None, args: argparse.Namespace) -> None:
        self.base = studio_url.rstrip("/")
        self.tab_id = tab_id
        self.template_path = template_path
        self.args = args
        self.run_id = f"magi2_reflow_{int(time.time())}"
        self.enabled = bool(self.base)

    def _post(self, path: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base}{path}",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
        except Exception:
            pass

    def start(self, n_pairs: int) -> None:
        if not self.enabled:
            return
        graph_obj = None
        if self.template_path is not None and self.template_path.is_file():
            try:
                tpl = json.loads(self.template_path.read_text(encoding="utf-8"))
                nodes = tpl.get("nodes") or []
                for n in nodes:
                    p = n.setdefault("params", {})
                    if n.get("id") == "tr_magi2":
                        p["max_steps"] = int(self.args.steps)
                        p["grad_accum"] = int(self.args.grad_accum)
                        p["save_every_steps"] = int(self.args.save_every)
                        p["output_dir"] = str(self.args.out_dir)
                    elif n.get("id") == "lora_magi2":
                        p["rank"] = int(self.args.rank)
                        p["alpha"] = float(self.args.alpha)
                    elif n.get("id") == "opt_magi2":
                        p["learning_rate"] = float(self.args.lr)
                    elif n.get("id") == "ds_magi2":
                        p["source_uri"] = str(self.args.dataset_repo or self.args.pairs_dir)
                graph_obj = {"nodes": nodes, "edges": tpl.get("edges") or []}
                self._post(
                    "/api/workspaces/push",
                    {
                        "tab_id": self.tab_id,
                        "name": "MAGI-2 Reflow 6-Step (Live)",
                        "modality": "video",
                        "activate": True,
                        "nodes": nodes,
                        "edges": tpl.get("edges") or [],
                    },
                )
            except Exception:
                pass
        self._post(
            "/api/runs/external/start",
            {
                "tab_id": self.tab_id,
                "run_id": self.run_id,
                "workflow_name": "MAGI-2 W4A8 Reflow 6-Step (Live)",
                "modality": "video",
                "max_steps": int(self.args.steps),
                "backend_engine": "MAGI-2 Reflow (streaming LoRA)",
                "summary": {"steps": int(self.args.steps), "pairs": n_pairs, "rank": int(self.args.rank)},
                "graph": graph_obj,
            },
        )
        self.log(f"[Reflow] Live Studio connected: {n_pairs} pairs, rank={self.args.rank}, lr={self.args.lr}, steps={self.args.steps}")

    def log(self, message: str, level: str = "info") -> None:
        self._post("/api/runs/external/log", {"tab_id": self.tab_id, "run_id": self.run_id, "level": level, "message": message})

    def step(
        self,
        step_num: int,
        loss: float,
        vid_loss: float,
        aud_loss: float,
        grad_norm: float,
        lr: float,
        step_ms: float,
        vram_mb: int,
        sample_name: str,
        n_pairs: int,
    ) -> None:
        if not self.enabled:
            return
        psnr = float(-10.0 * math.log10(max(loss, 1e-8)))
        gpu = _query_gpu_telemetry()
        def _c(label: str, val: str, ck: str, cv: float, **extra: Any) -> dict[str, Any]:
            return {"primary_label": label, "primary_value": val, "chart_key": ck, "chart_value": cv,
                    "step_ms": round(step_ms, 1), "load_ms": 0.0, "vram_mb": 0, **extra}
        per_node = {
            "ds_magi2": _c("Pairs", f"{n_pairs} live", "step_ms", 0.0, details={"dataset": str(self.args.dataset_repo or self.args.pairs_dir), "current_file": sample_name}),
            "te_magi2": _c("Cached", "Qwen3.5 5120d", "tokens", 0.0),
            "vae_magi2": _c("Latents", "Wan2.2 + EAR", "step_ms", 0.0),
            "cache_magi2": _c("Reflow Pair", sample_name, "step_ms", 0.0),
            "dit_magi2": _c("Fwd + Rev Bwd", f"{step_ms / 1000:.1f}s", "step_ms", step_ms, vram_mb=vram_mb, details={"peak_vram_mb": vram_mb}),
            "lora_magi2": _c("Rank", f"r={self.args.rank} a={int(self.args.alpha)}", "loss", loss),
            "loss_magi2": _c("Loss", f"{loss:.5f}", "loss", loss, details={"video_mse": round(vid_loss, 5), "audio_mse": round(aud_loss, 5)}),
            "opt_magi2": _c("LR / Grad", f"{lr:.2e}", "grad_norm", grad_norm, details={"grad_norm": round(grad_norm, 4)}),
            "tr_magi2": _c("Step", f"{step_num}/{self.args.steps}", "loss", loss, details={"step_ms": round(step_ms, 1)}),
            "distill_magi2": _c("V/A MSE", f"{vid_loss:.4f} / {aud_loss:.4f}", "loss", loss),
            "met_magi2": _c("PSNR", f"{psnr:.2f} dB", "loss", loss, details=gpu),
        }
        loss_breakdown = {
            "total": {"label": "Total Loss", "color": "#2dd4bf", "raw": round(loss, 5), "weight": 1.0, "weighted": round(loss, 5)},
            "video_mse": {"label": "Video MSE", "color": "#60a5fa", "raw": round(vid_loss, 5), "weight": 1.0, "weighted": round(vid_loss, 5)},
            "audio_mse": {"label": "Audio MSE", "color": "#f59e0b", "raw": round(aud_loss, 5), "weight": 1.0, "weighted": round(aud_loss, 5)},
        }
        self._post(
            "/api/runs/external/step",
            {
                "tab_id": self.tab_id,
                "run_id": self.run_id,
                "step": step_num,
                "max_steps": int(self.args.steps),
                "loss": loss,
                "grad_norm": grad_norm,
                "lr": lr,
                "psnr": psnr,
                "vram_mb": vram_mb,
                "step_ms": step_ms,
                "sample_name": sample_name,
                "loss_breakdown": loss_breakdown,
                "per_node": per_node,
                **gpu,
            },
        )

    def finish(self, status: str = "completed", error_message: str | None = None) -> None:
        self._post("/api/runs/external/finish", {"tab_id": self.tab_id, "run_id": self.run_id, "status": status, "error_message": error_message})


def _download_pairs(repo_id: str, pairs_dir: Path, token_file: Path, max_pairs: int = 0) -> list[Path]:
    from huggingface_hub import HfApi, hf_hub_download

    pairs_dir.mkdir(parents=True, exist_ok=True)
    local_root = pairs_dir.parent if pairs_dir.name == "pairs" else pairs_dir
    tok = token_file.read_text(encoding="utf-8").strip() if token_file.is_file() else None
    api = HfApi(token=tok)
    files = sorted(
        f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        if f.startswith("pairs/pair_") and f.endswith(".safetensors")
    )
    if max_pairs > 0:
        files = files[:max_pairs]
    out: list[Path] = []
    for fn in files:
        local = local_root / fn
        if not local.is_file():
            dl = hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset", token=tok, local_dir=str(local_root))
            local = Path(dl)
        out.append(local)
    return out


def _run_training(args: argparse.Namespace) -> int:
    node_dir = args.node_dir.expanduser().resolve()
    sys.path.insert(0, str(node_dir))
    from backend.pipeline import ensure_magi2_imports  # type: ignore
    from backend.w4a8_ops import (  # type: ignore
        StreamingMagi2Wrapper,
        _set_module_param,
        chunked_hyper_post,
        chunked_hyper_pre,
        chunked_post_adapter_forward,
        chunked_pre_adapter_forward,
        dequant_w4a8,
    )

    ensure_magi2_imports(args.magi2_dir)
    import inference.model.magi2 as magi2_mod  # type: ignore
    from inference.common.magi2_config import load_config  # type: ignore
    from inference.model.magi2 import ForwardContext, Magi2Transformer, TEXT, swiglu7  # type: ignore
    from inference.pipeline.data_proxy import References, Sequence, sinusoidal_embedding_1d, tokens  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # Gather training pairs
    if args.dataset_repo:
        pair_paths = _download_pairs(args.dataset_repo, args.pairs_dir, args.hf_token_file, args.max_pairs)
    else:
        pair_paths = sorted(args.pairs_dir.glob("pair_*.safetensors"))
    if not pair_paths:
        raise RuntimeError(f"No pair_*.safetensors found (repo={args.dataset_repo!r}, dir={args.pairs_dir})")
    print(f"[REFLOW-TRAIN] Loaded {len(pair_paths)} pairs | rank={args.rank} alpha={args.alpha} lr={args.lr}", flush=True)

    cfg = load_config(str(args.magi2_dir / "configs" / "magi2.json"))
    ec = cfg.evaluation_config
    with torch.device("meta"):
        model = Magi2Transformer(cfg.arch_config)
    model.reset_buffers()

    wrapper = StreamingMagi2Wrapper(
        model,
        args.unet,
        device=device,
        ram_cache_gb=args.ram_cache_gb,
        vram_cache_gb=args.vram_cache_gb,
        top_k_override=8,
        experts_per_batch=256,
        token_chunk=1024,
        prefetch=True,
        fast_grouped_mm=True,
        direct_io=True,
        cache_mode="Off (Exact)",
        total_steps=1,
        batch_size=1,
    )

    adapters = _build_adapters(model, args.rank, args.alpha)
    for adp in adapters.values():
        adp.to(device)
    params = [p for adp in adapters.values() for p in adp.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_layers = len(model.block.layers)
    bridge = _StudioBridge(
        args.studio_url,
        args.tab_id,
        Path(args.template_path) if args.template_path else None,
        args,
    )
    bridge.start(len(pair_paths))

    def _load_non_moe_bf16(li: int) -> None:
        layer = model.block.layers[li]
        markers = wrapper._layer_markers.get(li, {})
        non_moe = wrapper._get_non_moe_dict(li)
        consumed: set[str] = set()
        for pfx, m in markers.items():
            for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "comfy_quant"):
                consumed.add(f"{pfx}.{sfx}")
            local = pfx.split(f"block.layers.{li}.", 1)[1]
            if local.endswith(("moe_mlp.W_gate_up", "moe_mlp.W_down")):
                continue
            bits = wrapper._BITS_BY_FORMAT[m["format"]]
            gs = int(m.get("group_size", 16))
            rot = int(m.get("convrot_groupsize", 256))
            q = non_moe[f"{pfx}.weight"].to(device)
            sr = non_moe[f"{pfx}.weight_s_rel"].to(device)
            sc = non_moe[f"{pfx}.weight_s_channel"].to(device)
            cb_t = non_moe.get(f"{pfx}.weight_codebook")
            cb = cb_t.to(device) if cb_t is not None else None
            w = dequant_w4a8(q, sr, sc, cb, group_size=gs, convrot_groupsize=rot, bits=bits, out_dtype=torch.bfloat16)
            _set_module_param(layer, f"{local}.weight", w)
            del q, sr, sc, cb
        for key in wrapper._layer_keys.get(li, ()):
            if key in consumed:
                continue
            local_k = key.split(f"block.layers.{li}.", 1)[1]
            _set_module_param(layer, local_k, non_moe[key].to(device))

    def _forward_layer_with_lora(li: int, h_in: torch.Tensor, rope: torch.Tensor, ctx: Any, routed_const: torch.Tensor | None) -> torch.Tensor:
        layer = model.block.layers[li]
        is_moe = hasattr(layer.mlp, "moe_mlp")
        saved: dict[str, Any] = {}
        for sfx in _target_suffixes(is_moe):
            mod = layer.get_submodule(sfx)
            adp = adapters[f"block.layers.{li}.{sfx}"]
            orig_f = mod.forward
            saved[sfx] = orig_f

            def _mk(m_obj, base_fn, a_obj):
                def _f(x_in: torch.Tensor, sz: list[int] | None = None) -> torch.Tensor:
                    bo = base_fn(x_in, sz) if m_obj.num_modality > 1 else base_fn(x_in)
                    return bo + a_obj.delta(x_in, sz if m_obj.num_modality > 1 else None)

                return _f

            mod.forward = _mk(mod, orig_f, adp)

        orig_attn_fn = magi2_mod.attention_with_sinks
        magi2_mod.attention_with_sinks = _attention_with_sinks_autograd
        try:
            S = h_in.shape[0]
            s = h_in.view(S, layer.n, -1)
            hp_a, hr_a, inp_a = layer.mhc_attn.pre(s, ctx)
            s = layer.mhc_attn.post(s, layer.attention(inp_a, rope, ctx), hp_a, hr_a)
            hp_m, hr_m, inp_m = layer.mhc_mlp.pre(s, ctx)
            sizes = list(ctx.sizes)
            x_norm = layer.mlp.pre_norm(inp_m, sizes)
            if is_moe:
                assert routed_const is not None
                out_m = routed_const.to(device=x_norm.device, dtype=x_norm.dtype)
                gu_s = layer.mlp.shared_gate_up_proj(x_norm)
                out_m = out_m + layer.mlp.shared_down_proj(swiglu7(gu_s).to(x_norm.dtype))
                off = 0
                num_mod = len(sizes)
                parts = []
                for j, sz in enumerate(sizes):
                    if sz <= 0:
                        continue
                    sub_sz = [sz if k == j else 0 for k in range(num_mod)]
                    gu_m = layer.mlp.modality_gate_up_proj(x_norm[off : off + sz], sub_sz)
                    parts.append(layer.mlp.modality_down_proj(swiglu7(gu_m).to(x_norm.dtype), sub_sz))
                    off += sz
                if parts:
                    out_m = out_m + torch.cat(parts, dim=0)
            else:
                gu = layer.mlp.gate_up_proj(x_norm, sizes)
                out_m = layer.mlp.down_proj(swiglu7(gu).to(x_norm.dtype), sizes)
            s = layer.mhc_mlp.post(s, out_m, hp_m, hr_m)
            return s.reshape(S, -1)
        finally:
            magi2_mod.attention_with_sinks = orig_attn_fn
            for sfx, orig_f in saved.items():
                layer.get_submodule(sfx).forward = orig_f

    run_status = "completed"
    run_err: str | None = None
    try:
        for step in range(1, args.steps + 1):
            if args.dataset_repo and args.refresh_every > 0 and step > 1 and step % args.refresh_every == 0:
                try:
                    new_paths = _download_pairs(args.dataset_repo, args.pairs_dir, args.hf_token_file, args.max_pairs)
                    if len(new_paths) != len(pair_paths):
                        msg = f"[REFLOW-TRAIN] Refreshed dataset: {len(pair_paths)} -> {len(new_paths)} pairs"
                        print(msg, flush=True)
                        bridge.log(msg)
                    pair_paths = new_paths
                except Exception as exc:
                    print(f"[REFLOW-TRAIN] WARN: dataset refresh failed ({exc}); keeping {len(pair_paths)} pairs", flush=True)
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            acc_loss = 0.0
            acc_v_loss = 0.0
            acc_a_loss = 0.0
            last_pair_name = ""

            for _ in range(args.grad_accum):
                p_path = rng.choice(pair_paths)
                last_pair_name = p_path.name
                data = load_file(str(p_path), device="cpu")
                x0_v = data["x0_video"].float().to(device)
                x0_a = data["x0_audio"].float().to(device)
                x1_v = data["x1_video"].float().to(device)
                x1_a = data["x1_audio"].float().to(device)
                text_t = data["text"].to(device)

                t_v, t_a = sample_reflow_timesteps(rng, args.video_shift, args.audio_shift)
                xt_v = (1.0 - t_v) * x0_v + t_v * x1_v
                xt_a = (1.0 - t_a) * x0_a + t_a * x1_a
                target_v = x1_v - x0_v
                target_a = x1_a - x0_a

                _, t_grid, h_grid, w_grid = x0_v.shape
                seq = Sequence(
                    ec.data_proxy_config,
                    grid=(t_grid, h_grid, w_grid),
                    fps=12.5,
                    stride=ec.vae_stride[0],
                    audio_len=x0_a.shape[0],
                    text=text_t,
                    refs=References(audios=[], images=[], videos=[], audio_parents=[]),
                    device=device,
                )
                ctx = ForwardContext(seq.modality, seq.valid)
                rope = model.pre_adapter.rope(seq.coords)
                text_rows = seq.text[: int((seq.modality == TEXT).sum())]

                with torch.no_grad():
                    raw_t = torch.zeros(seq.total, device=device)
                    raw_t[: seq.V] = t_v
                    if seq.A:
                        raw_t[seq.V : seq.V + seq.A] = t_a
                    tf = sinusoidal_embedding_1d(ec.data_proxy_config.time_channel_dim, raw_t)
                    tf[seq.valid :] = 0
                    x_b = seq.static_x.clone()
                    x_b[: seq.V, : xt_v.shape[0]] = tokens(xt_v).float()
                    if seq.A:
                        x_b[seq.V : seq.V + seq.A, : xt_a.shape[1]] = xt_a.float()
                    hid = chunked_pre_adapter_forward(model.pre_adapter, x_b, text_rows, seq.modality)
                    hid[:, : tf.shape[-1]] = tf.to(hid.dtype)
                    hid = hid[ctx.perm]

                    saved_h: list[torch.Tensor] = []
                    saved_routed: dict[int, torch.Tensor] = {}
                    for li in range(n_layers):
                        saved_h.append(hid.detach().cpu())
                        layer = model.block.layers[li]
                        wrapper._load_layer(li)
                        try:
                            if hasattr(layer.mlp, "moe_mlp"):
                                # Capture frozen routed output cleanly
                                s = hid.view(hid.shape[0], layer.n, -1)
                                hp_a, hr_a, inp_a = chunked_hyper_pre(layer.mhc_attn, s, ctx)
                                s = chunked_hyper_post(s, layer.attention(inp_a, rope, ctx), hp_a, hr_a)
                                _, _, inp_m = chunked_hyper_pre(layer.mhc_mlp, s, ctx)
                                x_norm = layer.mlp.pre_norm(inp_m, list(ctx.sizes))
                                routed = layer.mlp.merge_linear(layer.mlp.moe_mlp(layer.mlp.split_linear(x_norm)))
                                saved_routed[li] = routed.detach().to(device="cpu", dtype=torch.bfloat16)
                                del s, hp_a, hr_a, inp_a, inp_m, x_norm, routed
                                hid = _forward_layer_with_lora(li, hid, rope, ctx, saved_routed[li])
                            else:
                                hid = _forward_layer_with_lora(li, hid, rope, ctx, None)
                        finally:
                            wrapper._unload_layer(li)
                    h_final_cpu = hid.detach().cpu()

                # PostAdapter + exact shifted Rectified Flow loss (standard autograd-safe forward!)
                h_last = h_final_cpu.to(device).requires_grad_(True)
                out_b = model.post_adapter(h_last[ctx.inv_perm], seq.modality)
                pred_v = out_b[: seq.V, : xt_v.shape[0]].reshape(t_grid, h_grid, w_grid, -1).permute(3, 0, 1, 2)
                pred_a = out_b[seq.V : seq.V + seq.A]
                lv = F.mse_loss(pred_v, target_v)
                la = F.mse_loss(pred_a, target_a)
                loss = (lv + la) / float(args.grad_accum)
                loss.backward()
                acc_loss += float(loss.item())
                acc_v_loss += float(lv.item()) / float(args.grad_accum)
                acc_a_loss += float(la.item()) / float(args.grad_accum)
                grad_h = h_last.grad.detach()

                # Reverse analytical autograd backward (0 MoE SSD reads!)
                for li in reversed(range(n_layers)):
                    _load_non_moe_bf16(li)
                    try:
                        h_in = saved_h[li].to(device).requires_grad_(True)
                        h_out = _forward_layer_with_lora(li, h_in, rope, ctx, saved_routed.get(li))
                        h_out.backward(grad_h)
                        grad_h = h_in.grad.detach()
                    finally:
                        wrapper._unload_layer(li)

                saved_h.clear()
                saved_routed.clear()
                del x0_v, x0_a, x1_v, x1_a, text_t, seq, ctx, rope

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            opt.step()
            sched.step()
            dt = time.time() - t0
            lr_now = float(sched.get_last_lr()[0])
            vram_mb = int(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0
            msg = (
                f"[REFLOW-TRAIN] step {step:04d}/{args.steps:04d} | loss={acc_loss:.5f} "
                f"(v={acc_v_loss:.4f} a={acc_a_loss:.4f}) | grad={grad_norm:.3f} | "
                f"lr={lr_now:.2e} | {dt:.1f}s | {last_pair_name}"
            )
            print(msg, flush=True)
            bridge.step(step, acc_loss, acc_v_loss, acc_a_loss, grad_norm, lr_now, dt * 1000.0, vram_mb, last_pair_name, len(pair_paths))
            bridge.log(msg)
            if step % args.save_every == 0 or step == args.steps:
                ckpt = out_dir / f"magi2_reflow_6step_s{step:04d}.safetensors"
                save_lora_checkpoint(adapters, ckpt, args.rank, args.alpha, {"step": str(step), "loss": f"{acc_loss:.6f}"})
                smsg = f"[REFLOW-TRAIN] Saved {ckpt}"
                print(smsg, flush=True)
                bridge.log(smsg)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    except Exception as exc:
        run_status = "error"
        run_err = f"{type(exc).__name__}: {exc}"
        bridge.log(f"[REFLOW-TRAIN] ERROR: {run_err}", level="error")
        raise
    finally:
        bridge.finish(status=run_status, error_message=run_err)
        wrapper.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 W4A8 6-step Reflow LoRA trainer.")
    ap.add_argument("--verify-only", action="store_true", help="Run synthetic gradient + parity self-test and exit.")
    ap.add_argument("--dataset-repo", type=str, default="")
    ap.add_argument("--pairs-dir", type=Path, default=Path("/app/workspace/reflow_pairs"))
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("/app/workspace/reflow_lora"))
    ap.add_argument("--node-dir", type=Path, default=Path("/home/alissonerdx/ComfyUI-MAGI2-W4A8"))
    ap.add_argument("--unet", type=Path, default=Path("/app/workspace/models/magi2_w4a8_int.safetensors"))
    ap.add_argument("--magi2-dir", type=Path, default=Path("/app/workspace/MAGI-2"))
    ap.add_argument("--hf-token-file", type=Path, default=Path("/app/workspace/.hf_token"))
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--refresh-every", type=int, default=25, help="Re-poll HF dataset repo every N steps (0 disables).")
    ap.add_argument("--vram-cache-gb", type=float, default=60.0)
    ap.add_argument("--ram-cache-gb", type=float, default=180.0)
    ap.add_argument("--video-shift", type=float, default=7.0)
    ap.add_argument("--audio-shift", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--studio-url", type=str, default="", help="Optional LatentFlow Studio URL (e.g. http://127.0.0.1:8000) for live visual UI.")
    ap.add_argument("--tab-id", type=str, default="tab_magi2_reflow")
    ap.add_argument("--template-path", type=str, default="")
    args = ap.parse_args()
    if args.verify_only:
        return _run_verify_only(args.node_dir)
    return _run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
