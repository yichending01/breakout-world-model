"""The U-Net must keep the image shape, use every weight, and listen to the noise number."""

import pytest
import torch
from torch import nn

from wm.unet import NoiseEmbedding, ResidualBlock, UNet

V_SIZE = 256
HIDDEN = 64


def make_unet(in_channels: int = 3) -> UNet:
    torch.manual_seed(0)
    return UNet(in_channels, 3, HIDDEN, V_SIZE)


def random_inputs(batch: int = 2, in_channels: int = 3, seed: int = 1):
    # Own generator, so the inputs do not depend on the seed set in make_unet.
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, in_channels, 64, 64, generator=g), torch.randn(batch, generator=g)


# ---- ResidualBlock ----


@pytest.mark.parametrize("in_channels, out_channels", [(64, 64), (128, 64)])
def test_block_output_has_out_channels_and_the_same_size(in_channels, out_channels):
    block = ResidualBlock(in_channels, out_channels, V_SIZE)
    out = block(torch.randn(2, in_channels, 16, 16), torch.randn(2, V_SIZE))
    assert out.shape == (2, out_channels, 16, 16)


def test_block_shortcut_is_untouched_input_when_channels_match():
    assert isinstance(ResidualBlock(64, 64, V_SIZE).shortcut, nn.Identity)


def test_block_shortcut_is_a_1x1_conv_when_channels_differ():
    shortcut = ResidualBlock(128, 64, V_SIZE).shortcut
    assert isinstance(shortcut, nn.Conv2d)
    assert shortcut.kernel_size == (1, 1)


def test_block_uses_every_weight():
    # Catches a layer that is created but never called, e.g. conv2 used for both halves.
    block = ResidualBlock(128, 64, V_SIZE)
    block(torch.randn(2, 128, 16, 16), torch.randn(2, V_SIZE)).sum().backward()
    unused = [name for name, p in block.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_block_output_depends_on_v():
    block = ResidualBlock(64, 64, V_SIZE)
    x = torch.randn(2, 64, 16, 16)
    assert not torch.allclose(block(x, torch.randn(2, V_SIZE)), block(x, torch.randn(2, V_SIZE)))


# ---- NoiseEmbedding ----


def test_embedding_gives_one_vector_per_number():
    assert NoiseEmbedding(V_SIZE)(torch.randn(5)).shape == (5, V_SIZE)


def test_embedding_same_number_same_vector_different_number_different_vector():
    out = NoiseEmbedding(V_SIZE)(torch.tensor([0.75, -0.06, 0.75]))
    assert torch.equal(out[0], out[2])
    assert not torch.allclose(out[0], out[1])


def test_embedding_frequencies_are_saved_but_not_trained():
    embedding = NoiseEmbedding(V_SIZE)
    assert "freqs" in embedding.state_dict()
    assert "freqs" not in dict(embedding.named_parameters())
    assert embedding.freqs.shape == (V_SIZE // 2,)


# ---- UNet ----


@pytest.mark.parametrize("batch", [1, 2])
def test_unet_returns_an_image_of_the_input_size(batch):
    x, c_noise = random_inputs(batch)
    assert make_unet()(x, c_noise).shape == (batch, 3, 64, 64)


def test_unet_accepts_stacked_history_channels():
    # Session 3: noisy frame + 4 past frames = 15 channels in, still 3 out.
    x, c_noise = random_inputs(in_channels=15)
    assert make_unet(in_channels=15)(x, c_noise).shape == (2, 3, 64, 64)


def test_unet_uses_every_weight():
    x, c_noise = random_inputs()
    unet = make_unet()
    unet(x, c_noise).sum().backward()
    unused = [name for name, p in unet.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_unet_output_depends_on_the_noise_number():
    x, c_noise = random_inputs()
    unet = make_unet()
    assert not torch.allclose(unet(x, c_noise), unet(x, c_noise + 1.0))


def test_unet_output_depends_on_the_image():
    x, c_noise = random_inputs()
    other_x, _ = random_inputs(seed=2)
    unet = make_unet()
    assert not torch.allclose(unet(x, c_noise), unet(other_x, c_noise))


def test_unet_treats_each_image_in_a_batch_separately():
    # Changing image 1 must not change the output for image 0.
    x, c_noise = random_inputs()
    unet = make_unet()
    changed = x.clone()
    changed[1] = torch.randn_like(changed[1])
    assert torch.allclose(unet(x, c_noise)[0], unet(changed, c_noise)[0], atol=1e-5)


def test_unet_gives_the_same_output_twice():
    x, c_noise = random_inputs()
    unet = make_unet()
    assert torch.equal(unet(x, c_noise), unet(x, c_noise))


def test_unet_has_18_residual_blocks():
    blocks = [m for m in make_unet().modules() if isinstance(m, ResidualBlock)]
    assert len(blocks) == 18
