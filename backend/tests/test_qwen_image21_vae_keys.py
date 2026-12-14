import pytest
import torch

from latentflow.models.qwen_image21.vae_keys import vae_tensor


@pytest.mark.parametrize(("key", "target"), [
    ("conv1.weight", "quant_conv.weight"),
    ("conv2.weight", "post_quant_conv.weight"),
    ("encoder.conv1.weight", "encoder.conv_in.weight"),
    ("decoder.head.2.weight", "decoder.conv_out.weight"),
    ("decoder.middle.1.proj.weight", "decoder.mid_block.attentions.0.proj.weight"),
    ("encoder.middle.2.residual.6.weight", "encoder.mid_block.resnets.1.conv2.weight"),
    ("decoder.upsamples.2.upsamples.0.shortcut.weight", "decoder.up_blocks.2.resnets.0.conv_shortcut.weight"),
    ("encoder.downsamples.1.downsamples.2.time_conv.weight", "encoder.down_blocks.1.downsampler.time_conv.weight"),
    ("decoder.upsamples.0.upsamples.3.resample.1.weight", "decoder.up_blocks.0.upsampler.resample.1.weight"),
])
def test_comfy_vae_keys(key, target):
    tensor = torch.arange(18).reshape(2, 1, 1, 3, 3)
    name, result = vae_tensor(key, tensor)
    assert name == target
    torch.testing.assert_close(result, tensor[:, :, 0])


def test_native_and_non_singleton_kernels_are_preserved():
    name = "encoder.down_blocks.0.resnets.0.conv1.weight"
    for shape in ((2, 1, 3, 3), (2, 1, 3, 3, 3)):
        tensor = torch.zeros(shape)
        key, value = vae_tensor(name, tensor)
        assert key == name and value is tensor
