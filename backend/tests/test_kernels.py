from __future__ import annotations

from latentflow.engine.kernels import probe_installed_kernels, resolve_and_apply_kernels


def test_kernel_accelerator_auto_and_safe_fallback() -> None:
    info = probe_installed_kernels()
    assert "sm" in info
    assert "flash_attn_2" in info

    auto_plan = resolve_and_apply_kernels({"attention_backend": "auto", "enable_tf32": True}, for_training=True)
    assert auto_plan.resolved in ("flash_attn_3", "flash_attn_2", "sdpa_flash", "sdpa_math")

    # SageAttention in training mode should safely fall back with an informative warning
    sage_plan = resolve_and_apply_kernels(
        {"attention_backend": "sage_attn", "fallback_to_sdpa": True},
        for_training=True,
    )
    assert sage_plan.resolved in ("sdpa_flash", "sdpa_math")
    assert len(sage_plan.warnings) >= 1
