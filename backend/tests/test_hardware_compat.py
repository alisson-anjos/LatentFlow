from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from latentflow.engine import gpu, kernels
from latentflow.training import trainer as trainer_mod
from latentflow.training.backends.base import TrainingBackend


def _load_ensure_gpu_runtime():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "ensure_gpu_runtime.py"
    spec = importlib.util.spec_from_file_location("ensure_gpu_runtime", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_choose_pytorch_wheel_matrix() -> None:
    mod = _load_ensure_gpu_runtime()
    assert "cu128" in mod.choose_pytorch_wheel((13, 0))[0]
    assert "cu128" in mod.choose_pytorch_wheel((12, 8))[0]
    assert "cu126" in mod.choose_pytorch_wheel((12, 6))[0]
    assert "cu124" in mod.choose_pytorch_wheel((12, 4))[0]
    assert "cu121" in mod.choose_pytorch_wheel((12, 2))[0]
    assert "cu118" in mod.choose_pytorch_wheel((11, 8))[0]
    assert "cu124" in mod.choose_pytorch_wheel(None)[0]


def test_detect_hardware_reports_cuda_mismatch(monkeypatch) -> None:
    monkeypatch.setattr(
        gpu,
        "_query_nvidia_smi_live",
        lambda: [{"index": 0, "name": "NVIDIA A100-SXM4-80GB", "vram_total_mb": 81920}],
    )
    monkeypatch.setattr(gpu, "_query_driver_info", lambda: ("550.90.07", "12.4"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _boom():
        raise RuntimeError("The NVIDIA driver on your system is too old")

    monkeypatch.setattr(torch.cuda, "init", _boom)
    hw = gpu.detect_hardware()
    assert hw["cuda_mismatch"] is True
    assert hw["driver_version"] == "550.90.07"
    assert hw["driver_cuda"] == "12.4"
    assert hw["gpu_arch"] is None
    assert hw["bf16_supported"] is False
    assert hw["fp8_supported"] is False
    assert "driver on your system is too old" in (hw["cuda_error"] or "")


@pytest.mark.parametrize(
    "sm,expected_tf32,expected_resolved",
    [
        (0, False, "sdpa_math"),
        (75, False, "sdpa_math"),
        (80, True, "sdpa_flash"),
        (89, True, "flash_attn_2"),
        (90, True, "flash_attn_3"),
        (120, True, "flash_attn_3"),
    ],
)
def test_kernels_resolution_across_architectures(monkeypatch, sm: int, expected_tf32: bool, expected_resolved: str) -> None:
    has_cuda = sm > 0
    monkeypatch.setattr(
        kernels,
        "probe_installed_kernels",
        lambda: {
            "has_cuda": has_cuda,
            "gpu_name": "FakeGPU" if has_cuda else "CPU",
            "sm": f"sm_{sm}" if has_cuda else "cpu",
            "sm_num": sm,
            "flash_attn_2": sm >= 89,
            "flash_attn_3": sm >= 90,
            "sage_attn": False,
            "xformers": False,
            "triton": has_cuda,
        },
    )
    orig_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    try:
        plan = kernels.resolve_and_apply_kernels({"attention_backend": "auto", "enable_tf32": True})
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn
    assert plan.tf32_enabled is expected_tf32
    assert plan.resolved == expected_resolved


def test_training_backend_picks_fp16_when_bf16_unsupported(monkeypatch) -> None:
    class _Dummy(TrainingBackend):
        name = "Dummy"

        def load_vae(self) -> None: ...
        def load_text_encoder(self) -> None: ...
        def encode_image(self, image): ...
        def encode_prompt(self, prompt): ...
        def load_transformer(self, gradient_checkpointing: bool) -> None: ...
        def add_lora(self, rank, alpha, targets, adapter, block_filter=""): ...
        def predict(self, noisy, sigma, conditioning, references=None): ...
        def decode_latent(self, latent): ...
        def sample(self, conditioning, negative, width, height, steps, cfg, seed): ...
        def release_text_encoder(self) -> None: ...
        def save_lora(self, path: Path) -> None: ...

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    b_fp16 = _Dummy({}, torch.device("cuda"))
    assert b_fp16.dtype is torch.float16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    b_bf16 = _Dummy({}, torch.device("cuda"))
    assert b_bf16.dtype is torch.bfloat16


def test_training_run_refuses_silent_cpu_fallback_on_cuda_mismatch(monkeypatch) -> None:
    monkeypatch.delenv("LATENTFLOW_ALLOW_CPU_WITH_GPU", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        trainer_mod,
        "read_config",
        lambda *a, **kw: SimpleNamespace(distributed_strategy="single_gpu", num_gpus=1),
    )
    monkeypatch.setattr(
        trainer_mod,
        "detect_hardware",
        lambda: {
            "cuda_mismatch": True,
            "gpus": [{"name": "NVIDIA A100-SXM4-80GB"}],
            "driver_cuda": "12.4",
            "torch_version": "2.11.0+cu128",
            "torch_cuda": "12.8",
            "cuda_error": "RuntimeError('driver too old')",
        },
    )
    fake_session = SimpleNamespace(run_id="r1")
    fake_plan = SimpleNamespace(nodes_by_id={})
    with pytest.raises(RuntimeError, match="Refusing silent CPU fallback"):
        trainer_mod.TrainingRun(object, fake_session, fake_plan, {}, 10, 1e-4, "mse(pred, target)", None, None)


def test_is_host_cuda_error_and_skips_reinstall(monkeypatch, tmp_path: Path) -> None:
    mod = _load_ensure_gpu_runtime()
    assert mod.is_host_cuda_error("RuntimeError('Error 802: system not yet initialized')") is True
    assert mod.is_host_cuda_error("CUDA Error 804: forward compatibility was attempted on non supported HW") is True
    assert mod.is_host_cuda_error("nvidia-fabricmanager inactive") is True
    assert mod.is_host_cuda_error("The NVIDIA driver on your system is too old") is False
    assert mod.is_host_cuda_error(None) is False

    diag_file = tmp_path / "hardware_runtime.json"
    monkeypatch.setenv("LATENTFLOW_HW_DIAG", str(diag_file))
    monkeypatch.delenv("LATENTFLOW_SKIP_CUDA_AUTOFIX", raising=False)
    monkeypatch.setattr(
        mod,
        "parse_nvidia_smi",
        lambda: {"has_nvidia_smi": True, "gpu_count": 1, "driver_version": "595.112.13", "driver_cuda": (13, 2), "gpu_names": ["A100"]},
    )
    monkeypatch.setattr(
        mod,
        "probe_torch_cuda",
        lambda _exe=None: {
            "torch_version": "2.11.0+cu128",
            "torch_cuda": "12.8",
            "cuda_available": False,
            "error": "RuntimeError('Error 802: system not yet initialized')",
        },
    )

    called = {"install": False}

    def _no_install(*_a, **_kw):
        called["install"] = True
        raise AssertionError("subprocess.run must NOT reinstall PyTorch on host Error 802")

    monkeypatch.setattr(mod.subprocess, "run", _no_install)
    report = mod.ensure_gpu_runtime()
    assert report["action"] == "host_error_unrecoverable"
    assert "Fabric Manager" in report["hint"]
    assert called["install"] is False
    assert diag_file.is_file()

