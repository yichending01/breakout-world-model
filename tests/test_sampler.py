"""The sampler must visit the right noise levels, start from scaled static, and end on the last guess.

Since session 3 it takes the 4 past frames, (B, 4, 3, 64, 64), and the 4 past actions, (B, 4),
and gives both to the U-Net unchanged on every round. Batch size and device come from the past frames.
"""

import pytest
import torch
from torch import nn

from wm import edm, sampler
from wm.unet import UNet


def random_past(batch: int = 2, seed: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 4, 3, 64, 64, generator=g) * 2 - 1


def random_actions(batch: int = 2, seed: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 4, (batch, 4), generator=g)


def small_unet() -> UNet:
    torch.manual_seed(0)
    return UNet(15, 3, 64, 256)


class FixedGuessNet(nn.Module):
    """A stand-in U-Net whose denoised guess is always the same flat image.

    It works backwards from the inputs a real U-Net gets (the noisy frame is the first
    3 of the 15 channels), so that edm.denoise returns `value` everywhere. It also
    records, for every call: the noise level, the spread of the noisy part, the past
    frames part, and the actions.
    """

    def __init__(self, value: float = 0.3):
        super().__init__()
        self.value = value
        self.sigmas: list[float] = []
        self.input_spreads: list[float] = []
        self.past_parts: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []

    def forward(self, x, c_noise, actions):
        noisy_part = x[:, :3]
        sigma = (4 * c_noise).exp()
        self.sigmas.append(sigma[0].item())
        self.input_spreads.append(noisy_part.std().item())
        self.past_parts.append(x[:, 3:].clone())
        self.actions.append(actions.clone())
        c_in, c_skip, c_out, _ = edm.coefficients(sigma)
        return (torch.full_like(noisy_part, self.value) - c_skip * (noisy_part / c_in)) / c_out


# ---- noise_levels ----


def test_default_levels_are_diamonds_three_step_schedule():
    assert sampler.noise_levels() == pytest.approx([5.0, 0.2831, 0.002, 0.0], abs=1e-4)


@pytest.mark.parametrize("rounds", [2, 3, 5, 10])
def test_levels_fall_from_max_to_min_and_end_at_zero(rounds):
    levels = sampler.noise_levels(rounds)
    assert len(levels) == rounds + 1
    assert levels[0] == pytest.approx(sampler.SAMPLER_SIGMA_MAX)
    assert levels[-2] == pytest.approx(sampler.SAMPLER_SIGMA_MIN)
    assert levels[-1] == 0
    assert all(a > b for a, b in zip(levels[:-1], levels[1:]))  # strictly falling, so never negative


def test_levels_crowd_towards_low_noise():
    # rho = 7 puts more of the levels at the low-noise end, where fine detail is decided.
    levels = sampler.noise_levels(10)[:-1]
    assert sum(level < 0.5 for level in levels) > sum(level >= 0.5 for level in levels)


# ---- sample ----


@pytest.mark.parametrize("batch_size", [1, 4])
def test_sample_returns_one_frame_per_window_without_gradients(batch_size):
    torch.manual_seed(0)
    frames = sampler.sample(small_unet(), random_past(batch_size), random_actions(batch_size))
    assert frames.shape == (batch_size, 3, 64, 64)
    assert not frames.requires_grad
    assert torch.isfinite(frames).all()


@pytest.mark.parametrize("rounds", [2, 3, 5])
def test_sample_calls_the_unet_once_per_round_at_each_level(rounds):
    net = FixedGuessNet()
    sampler.sample(net, random_past(), random_actions(), rounds)
    assert net.sigmas == pytest.approx(sampler.noise_levels(rounds)[:-1], rel=1e-3)


def test_sample_starts_from_static_scaled_by_the_first_level():
    # Static times sigma_max, then times c_in, has spread 1. Unscaled static would give about 0.2.
    net = FixedGuessNet()
    torch.manual_seed(0)
    sampler.sample(net, random_past(16), random_actions(16))
    assert net.input_spreads[0] == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("rounds", [2, 3, 10])
def test_sample_ends_on_the_last_guess(rounds):
    # The final level is 0, so nothing of the noisy image is kept.
    frames = sampler.sample(FixedGuessNet(0.3), random_past(), random_actions(), rounds)
    assert torch.allclose(frames, torch.full_like(frames, 0.3), atol=1e-5)


def test_every_round_gets_the_same_past_frames_and_actions():
    # Only the noisy frame changes between rounds; the conditioning is fixed.
    past, actions = random_past(), random_actions()
    net = FixedGuessNet()
    sampler.sample(net, past, actions, rounds=5)
    assert len(net.past_parts) == 5
    for past_part, seen_actions in zip(net.past_parts, net.actions):
        assert torch.allclose(past_part, past.flatten(1, 2) / edm.SIGMA_DATA)
        assert torch.equal(seen_actions, actions)


def test_sample_leaves_the_past_frames_and_actions_alone():
    past, actions = random_past(), random_actions()
    past_before, actions_before = past.clone(), actions.clone()
    sampler.sample(small_unet(), past, actions)
    assert torch.equal(past, past_before)
    assert torch.equal(actions, actions_before)


def test_same_seed_same_frames_and_different_seed_different_frames():
    unet, past, actions = small_unet(), random_past(), random_actions()
    torch.manual_seed(1)
    first = sampler.sample(unet, past, actions)
    torch.manual_seed(1)
    again = sampler.sample(unet, past, actions)
    torch.manual_seed(2)
    other = sampler.sample(unet, past, actions)
    assert torch.equal(first, again)
    assert not torch.allclose(first, other)


def test_same_static_with_different_actions_or_past_frames_gives_different_frames():
    # The setup of the action-swap test: one seed, so any difference comes from the conditioning.
    unet, past, actions = small_unet(), random_past(), random_actions()
    torch.manual_seed(1)
    base = sampler.sample(unet, past, actions)
    torch.manual_seed(1)
    other_actions = sampler.sample(unet, past, (actions + 1) % 4)
    torch.manual_seed(1)
    other_past = sampler.sample(unet, random_past(seed=9), actions)
    assert not torch.allclose(base, other_actions, atol=1e-4)
    assert not torch.allclose(base, other_past, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_sample_runs_on_the_gpu_when_the_past_frames_are_there():
    frames = sampler.sample(small_unet().cuda(), random_past().cuda(), random_actions().cuda())
    assert frames.device.type == "cuda" and frames.shape == (2, 3, 64, 64)


# ---- latents: the static takes its shape from the history ----


def test_sample_follows_the_shape_of_a_latent_history():
    # Stage 2: 4 past latents of 16×16×4, so the U-Net takes 16 + 4 = 20 channels and returns 4.
    torch.manual_seed(0)
    unet = UNet(20, 4, 64, 256)
    g = torch.Generator().manual_seed(4)
    past = torch.randn(3, 4, 4, 16, 16, generator=g)
    out = sampler.sample(unet, past, random_actions(batch=3))
    assert out.shape == (3, 4, 16, 16)
