"""The EDM code must draw sensible noise levels, wrap the U-Net as the paper says, and score it fairly."""

import math

import pytest
import torch
from torch import nn

from wm import edm
from wm.unet import UNet


def random_frames(batch: int = 4, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 3, 64, 64, generator=g) * 2 - 1


def small_unet() -> UNet:
    torch.manual_seed(0)
    return UNet(3, 3, 64, 256)


class ZeroNet(nn.Module):
    """A stand-in U-Net that always answers zero, and remembers what it was given."""

    def forward(self, x, c_noise):
        self.seen_x, self.seen_c_noise = x, c_noise
        return torch.zeros_like(x)


class PerfectNet(nn.Module):
    """A stand-in U-Net that knows the clean frames and outputs exactly the EDM target.

    It recovers sigma and the noisy frames from its two inputs, so it uses nothing
    the real U-Net is not given, apart from the answer key.
    """

    def __init__(self, frames):
        super().__init__()
        self.frames = frames

    def forward(self, x, c_noise):
        sigma = (4 * c_noise).exp()
        c_in, c_skip, c_out, _ = edm.coefficients(sigma)
        noisy = x / c_in
        return (self.frames - c_skip * noisy) / c_out


# ---- sample_sigma ----


def test_sigma_is_one_number_per_frame_inside_the_limits():
    sigma = edm.sample_sigma(10_000, "cpu")
    assert sigma.shape == (10_000,)
    assert sigma.min() >= edm.SIGMA_MIN and sigma.max() <= edm.SIGMA_MAX


def test_log_sigma_follows_the_chosen_bell_curve():
    torch.manual_seed(0)
    log_sigma = edm.sample_sigma(200_000, "cpu").log()
    # The clamp at SIGMA_MAX and SIGMA_MIN trims the far tails, so allow a little slack.
    assert log_sigma.mean().item() == pytest.approx(edm.P_MEAN, abs=0.02)
    assert log_sigma.std().item() == pytest.approx(edm.P_STD, abs=0.02)


def test_sigma_values_differ_within_a_batch():
    assert edm.sample_sigma(32, "cpu").unique().numel() > 1


# ---- add_noise ----


def test_zero_noise_returns_the_frames():
    frames = random_frames()
    assert torch.equal(edm.add_noise(frames, torch.zeros(4)), frames)


def test_add_noise_leaves_the_clean_frames_alone():
    # The loss needs them afterwards as the answer key.
    frames = random_frames()
    before = frames.clone()
    edm.add_noise(frames, torch.full((4,), 5.0))
    assert torch.equal(frames, before)


def test_each_frame_gets_its_own_noise_level():
    noisy = edm.add_noise(torch.zeros(2, 3, 64, 64), torch.tensor([1.0, 5.0]))
    assert noisy[0].std().item() == pytest.approx(1.0, rel=0.05)
    assert noisy[1].std().item() == pytest.approx(5.0, rel=0.05)


def test_static_is_fresh_on_every_call():
    frames = random_frames()
    sigma = torch.ones(4)
    assert not torch.equal(edm.add_noise(frames, sigma), edm.add_noise(frames, sigma))


# ---- coefficients ----


def test_coefficients_match_the_whiteboard_table():
    # The sampler's three levels, as on the whiteboard's Level 3 detail table (2 decimals there).
    c_in, c_skip, c_out, c_noise = edm.coefficients(torch.tensor([5.0, 0.28, 0.002]))
    assert c_in.flatten().tolist() == pytest.approx([0.20, 1.75, 2.00], abs=0.006)
    assert c_skip.flatten().tolist() == pytest.approx([0.01, 0.76, 1.00], abs=0.006)
    assert c_out.flatten().tolist() == pytest.approx([0.50, 0.24, 0.002], abs=0.006)
    assert c_noise.flatten().tolist() == pytest.approx([0.40, -0.32, -1.55], abs=0.006)


def test_coefficient_shapes_fit_images_and_the_unet():
    c_in, c_skip, c_out, c_noise = edm.coefficients(torch.tensor([20.0, 0.8, 0.002]))
    for c in (c_in, c_skip, c_out):
        assert c.shape == (3, 1, 1, 1)  # multiplies a (B, C, H, W) image
    assert c_noise.shape == (3,)  # one number per image for the U-Net


def test_scaled_input_has_unit_spread_at_every_noise_level():
    # The reason c_in exists: data of spread SIGMA_DATA plus static of spread sigma, times c_in, has spread 1.
    torch.manual_seed(0)
    for sigma_value in (0.002, 0.8, 20.0):
        sigma = torch.full((16,), sigma_value)
        frames = torch.randn(16, 3, 64, 64) * edm.SIGMA_DATA
        c_in, *_ = edm.coefficients(sigma)
        assert (c_in * edm.add_noise(frames, sigma)).std().item() == pytest.approx(1.0, rel=0.02)


# ---- denoise ----


def test_near_zero_noise_returns_the_input():
    # From the plan: whatever the U-Net says, at tiny sigma the guess is the noisy frame itself.
    frames = random_frames()
    with torch.no_grad():
        denoised = edm.denoise(small_unet(), frames, torch.full((4,), edm.SIGMA_MIN))
    assert (denoised - frames).abs().max().item() < 0.02


def test_denoise_gives_the_unet_the_scaled_frame_and_c_noise():
    frames, sigma = random_frames(), torch.tensor([0.002, 0.5, 2.0, 20.0])
    net = ZeroNet()
    edm.denoise(net, frames, sigma)
    c_in, _, _, c_noise = edm.coefficients(sigma)
    assert torch.allclose(net.seen_x, c_in * frames)
    assert torch.allclose(net.seen_c_noise, sigma.log() / 4)
    assert torch.allclose(net.seen_c_noise, c_noise)


def test_denoise_keeps_c_skip_of_the_noisy_frame_when_the_unet_says_zero():
    frames, sigma = random_frames(), torch.tensor([0.002, 0.5, 2.0, 20.0])
    _, c_skip, _, _ = edm.coefficients(sigma)
    assert torch.allclose(edm.denoise(ZeroNet(), frames, sigma), c_skip * frames)


def test_denoise_with_a_perfect_unet_returns_the_clean_frames():
    frames, sigma = random_frames(), torch.tensor([0.01, 0.5, 2.0, 20.0])
    noisy = edm.add_noise(frames, sigma)
    assert torch.allclose(edm.denoise(PerfectNet(frames), noisy, sigma), frames, atol=1e-3)


def test_denoise_treats_each_image_at_its_own_noise_level():
    frames = random_frames(2)
    with torch.no_grad():
        denoised = edm.denoise(small_unet(), frames, torch.tensor([edm.SIGMA_MIN, 20.0]))
    assert (denoised[0] - frames[0]).abs().max().item() < 0.02
    assert (denoised[1] - frames[1]).abs().max().item() > 0.1


# ---- edm_loss ----


def test_loss_is_one_finite_positive_number():
    loss = edm.edm_loss(small_unet(), random_frames())
    assert loss.shape == ()
    assert math.isfinite(loss.item()) and loss.item() > 0


def test_a_perfect_unet_scores_zero_and_a_zero_unet_does_not():
    frames = random_frames()
    assert edm.edm_loss(PerfectNet(frames), frames).item() < 1e-4
    assert edm.edm_loss(ZeroNet(), frames).item() > 0.1


def test_loss_leaves_the_clean_frames_alone():
    frames = random_frames()
    before = frames.clone()
    edm.edm_loss(small_unet(), frames)
    assert torch.equal(frames, before)


def test_loss_sends_a_gradient_to_every_weight():
    unet = small_unet()
    edm.edm_loss(unet, random_frames()).backward()
    unused = [name for name, p in unet.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_loss_equals_the_weighted_error_of_the_denoised_frame(monkeypatch):
    # The two ways of writing the EDM loss must agree: plain error against the target (what the
    # code does) and error of the denoised frame against the clean frame, weighted by 1 / c_out^2.
    frames = random_frames()
    sigma = torch.tensor([0.05, 0.5, 2.0, 20.0])
    noisy = edm.add_noise(frames, sigma)
    monkeypatch.setattr(edm, "sample_sigma", lambda batch_size, device: sigma)
    monkeypatch.setattr(edm, "add_noise", lambda frames, sigma: noisy)

    unet = small_unet()
    with torch.no_grad():
        loss = edm.edm_loss(unet, frames)
        _, _, c_out, _ = edm.coefficients(sigma)
        weighted = (((edm.denoise(unet, noisy, sigma) - frames) / c_out) ** 2).mean()
    assert loss.item() == pytest.approx(weighted.item(), rel=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_loss_runs_on_the_gpu():
    loss = edm.edm_loss(small_unet().cuda(), random_frames().cuda())
    assert loss.device.type == "cuda" and math.isfinite(loss.item())
