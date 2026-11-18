"""The U-Net must keep the image shape, use every weight, and listen to the noise number and the actions."""

import pytest
import torch
from torch import nn

from wm.unet import NoiseEmbedding, ResidualBlock, UNet

V_SIZE = 256
HIDDEN = 64


IN_CHANNELS = 15  # the noisy frame (3) stacked with 4 past frames (12)


def make_unet(in_channels: int = IN_CHANNELS) -> UNet:
    torch.manual_seed(0)
    return UNet(in_channels, 3, HIDDEN, V_SIZE)


def random_inputs(batch: int = 2, in_channels: int = IN_CHANNELS, seed: int = 1):
    """An image, a noise number and 4 past actions per sample."""
    # Own generator, so the inputs do not depend on the seed set in make_unet.
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, in_channels, 64, 64, generator=g)
    c_noise = torch.randn(batch, generator=g)
    actions = torch.randint(0, 4, (batch, 4), generator=g)
    return x, c_noise, actions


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


def test_embedding_returns_waves_between_minus_one_and_one():
    # The MLP now lives in the U-Net, after the action vector is added, so these are raw sines and cosines.
    waves = NoiseEmbedding(V_SIZE)(torch.randn(5))
    assert waves.abs().max() <= 1.0
    assert list(NoiseEmbedding(V_SIZE).parameters()) == []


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
    # 15 channels in (noisy frame + 4 past frames), 3 out (the next frame).
    x, c_noise, actions = random_inputs(batch)
    assert make_unet()(x, c_noise, actions).shape == (batch, 3, 64, 64)


def test_unet_uses_every_weight():
    x, c_noise, actions = random_inputs()
    unet = make_unet()
    unet(x, c_noise, actions).sum().backward()
    unused = [name for name, p in unet.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_unet_output_depends_on_the_noise_number():
    x, c_noise, actions = random_inputs()
    unet = make_unet()
    assert not torch.allclose(unet(x, c_noise, actions), unet(x, c_noise + 1.0, actions))


def test_unet_output_depends_on_the_image():
    x, c_noise, actions = random_inputs()
    other_x, _, _ = random_inputs(seed=2)
    unet = make_unet()
    assert not torch.allclose(unet(x, c_noise, actions), unet(other_x, c_noise, actions))


def test_unet_treats_each_image_in_a_batch_separately():
    # Changing image 1 or its actions must not change the output for image 0.
    x, c_noise, actions = random_inputs()
    unet = make_unet()
    changed_x = x.clone()
    changed_x[1] = torch.randn_like(changed_x[1])
    changed_actions = actions.clone()
    changed_actions[1] = (changed_actions[1] + 1) % 4
    before = unet(x, c_noise, actions)[0]
    assert torch.allclose(before, unet(changed_x, c_noise, actions)[0], atol=1e-5)
    assert torch.allclose(before, unet(x, c_noise, changed_actions)[0], atol=1e-5)


def test_unet_gives_the_same_output_twice():
    x, c_noise, actions = random_inputs()
    unet = make_unet()
    assert torch.equal(unet(x, c_noise, actions), unet(x, c_noise, actions))


def test_unet_has_18_residual_blocks():
    blocks = [m for m in make_unet().modules() if isinstance(m, ResidualBlock)]
    assert len(blocks) == 18


# ---- UNet: action conditioning ----


def test_action_table_has_one_trained_row_per_action():
    unet = make_unet()
    assert unet.action_embedding.weight.shape == (4, V_SIZE // 4)  # 4 actions, 4 of them fill V_SIZE
    assert "action_embedding.weight" in dict(unet.named_parameters())
    assert "action_embedding.weight" in unet.state_dict()


def test_unet_output_depends_on_the_actions():
    # From the plan: the same frames with different actions must give different outputs.
    x, c_noise, _ = random_inputs(batch=1)
    unet = make_unet()
    outputs = [unet(x, c_noise, torch.full((1, 4), action)) for action in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.allclose(outputs[i], outputs[j], atol=1e-4), f"actions {i} and {j} give the same output"


@pytest.mark.parametrize("position", [0, 1, 2, 3])
def test_every_position_in_the_action_history_matters(position):
    # Position 3 is the newest action, the one that produces the frame being predicted.
    x, c_noise, _ = random_inputs(batch=1)
    unet = make_unet()
    actions = torch.zeros(1, 4, dtype=torch.long)
    changed = actions.clone()
    changed[0, position] = 3
    assert not torch.allclose(unet(x, c_noise, actions), unet(x, c_noise, changed), atol=1e-4)


def test_order_of_the_actions_matters():
    # Right-then-left is not left-then-right. Summing the four vectors would lose this; laying them end to end keeps it.
    x, c_noise, _ = random_inputs(batch=1)
    unet = make_unet()
    right_then_left = unet(x, c_noise, torch.tensor([[0, 0, 2, 3]]))
    left_then_right = unet(x, c_noise, torch.tensor([[0, 0, 3, 2]]))
    assert not torch.allclose(right_then_left, left_then_right, atol=1e-4)


def test_only_the_looked_up_rows_of_the_action_table_get_a_gradient():
    # A batch that never uses "left" (3) must leave the row for "left" alone.
    x, c_noise, _ = random_inputs()
    unet = make_unet()
    unet(x, c_noise, torch.tensor([[0, 1, 2, 0], [1, 1, 2, 2]])).sum().backward()
    grad = unet.action_embedding.weight.grad
    assert grad[:3].abs().sum(dim=1).min() > 0
    assert not grad[3].any()


def test_unet_rejects_an_action_outside_the_four():
    x, c_noise, _ = random_inputs(batch=1)
    with pytest.raises(IndexError):
        make_unet()(x, c_noise, torch.tensor([[0, 1, 2, 4]]))
