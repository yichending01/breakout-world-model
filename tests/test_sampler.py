"""The sampler must visit the right noise levels, start from scaled static, and end on the last guess."""

import pytest
import torch
from torch import nn

from wm import edm, sampler
from wm.unet import UNet


class FixedGuessNet(nn.Module):
    """A stand-in U-Net whose denoised guess is always the same flat image.

    It works backwards from the two inputs a real U-Net gets, so that edm.denoise
    returns `value` everywhere. It also records the noise level of every call and
    the spread of every input.
    """

    def __init__(self, value: float = 0.3):
        super().__init__()
        self.value = value
        self.sigmas: list[float] = []
        self.input_spreads: list[float] = []

    def forward(self, x, c_noise):
        sigma = (4 * c_noise).exp()
        self.sigmas.append(sigma[0].item())
        self.input_spreads.append(x.std().item())
        c_in, c_skip, c_out, _ = edm.coefficients(sigma)
        return (torch.full_like(x, self.value) - c_skip * (x / c_in)) / c_out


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
def test_sample_returns_frames_without_gradients(batch_size):
    torch.manual_seed(0)
    frames = sampler.sample(UNet(3, 3, 64, 256), batch_size, "cpu")
    assert frames.shape == (batch_size, 3, 64, 64)
    assert not frames.requires_grad
    assert torch.isfinite(frames).all()


@pytest.mark.parametrize("rounds", [2, 3, 5])
def test_sample_calls_the_unet_once_per_round_at_each_level(rounds):
    net = FixedGuessNet()
    sampler.sample(net, 2, "cpu", rounds)
    assert net.sigmas == pytest.approx(sampler.noise_levels(rounds)[:-1], rel=1e-3)


def test_sample_starts_from_static_scaled_by_the_first_level():
    # Static times sigma_max, then times c_in, has spread 1. Unscaled static would give about 0.2.
    net = FixedGuessNet()
    torch.manual_seed(0)
    sampler.sample(net, 16, "cpu")
    assert net.input_spreads[0] == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("rounds", [2, 3, 10])
def test_sample_ends_on_the_last_guess(rounds):
    # The final level is 0, so nothing of the noisy image is kept.
    frames = sampler.sample(FixedGuessNet(0.3), 2, "cpu", rounds)
    assert torch.allclose(frames, torch.full_like(frames, 0.3), atol=1e-5)


def test_same_seed_same_frames_and_different_seed_different_frames():
    unet = UNet(3, 3, 64, 256)
    torch.manual_seed(1)
    first = sampler.sample(unet, 2, "cpu")
    torch.manual_seed(1)
    again = sampler.sample(unet, 2, "cpu")
    torch.manual_seed(2)
    other = sampler.sample(unet, 2, "cpu")
    assert torch.equal(first, again)
    assert not torch.allclose(first, other)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_sample_runs_on_the_gpu():
    frames = sampler.sample(UNet(3, 3, 64, 256).cuda(), 2, "cuda")
    assert frames.device.type == "cuda" and frames.shape == (2, 3, 64, 64)
