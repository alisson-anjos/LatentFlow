from __future__ import annotations

from latentflow.core.arch_specs import DIT_SPECS
from latentflow.models.plugin_registry import ModelPluginSpec, find_model_plugin, register_model_plugin


def test_builtin_h3_plugin_is_registered() -> None:
    plugin = find_model_plugin("MiniMax-H3-Image")
    assert plugin is not None
    assert plugin.latent_channels == 24
    assert plugin.num_blocks == 50
    assert plugin.trainer_hook is not None


def test_registering_future_model_auto_syncs_into_core_specs() -> None:
    key = "FutureDiT-2027-Demo"
    try:
        register_model_plugin(
            ModelPluginSpec(
                arch_key=key,
                family="FutureDiT",
                modality="video",
                latent_channels=32,
                text_dim=4096,
                num_blocks=40,
                params_label="18B Demo",
                aliases=["future_dit_demo"],
            )
        )
        assert key in DIT_SPECS
        assert DIT_SPECS[key]["latent_channels"] == 32
        assert find_model_plugin("future_dit_demo") is not None
    finally:
        DIT_SPECS.pop(key, None)
