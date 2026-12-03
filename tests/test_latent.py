"""The latent scale must bring latents to the spread the diffusion code assumes, and undo itself exactly.

These run once wm/latent.py exists. It needs scale(latents, spread) and unscale(latents, spread),
where spread is the standard deviation measured by wm.data.encode_dataset.
"""

import pytest
import torch

from wm import edm

latent = pytest.importorskip("wm.latent", reason="wm/latent.py, the latent scale, is not written yet")


def latents_with_spread(spread: float, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(64, 4, 16, 16, generator=g) * spread


@pytest.mark.parametrize("spread", [3.35, 0.2, 11.0])
def test_scaled_latents_have_the_spread_the_diffusion_code_assumes(spread):
    scaled = latent.scale(latents_with_spread(spread), spread)
    assert scaled.std().item() == pytest.approx(edm.SIGMA_DATA, rel=0.02)


@pytest.mark.parametrize("spread", [3.35, 0.2, 11.0])
def test_unscale_undoes_scale(spread):
    latents = latents_with_spread(spread)
    assert torch.allclose(latent.unscale(latent.scale(latents, spread), spread), latents, rtol=1e-5, atol=1e-5)


def test_the_input_is_left_alone_and_keeps_its_shape():
    latents = latents_with_spread(3.35)
    before = latents.clone()
    scaled = latent.scale(latents, 3.35)
    assert torch.equal(latents, before)
    assert scaled.shape == latents.shape and scaled.dtype == latents.dtype
    window = latents[:5]  # what the dataset hands over: 5 latents in a row
    assert latent.scale(window, 3.35).shape == (5, 4, 16, 16)
